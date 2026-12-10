use ncnn_rust as ncnn;
use ncnn_rust::ParamSource;
use ncnn_rust::TensorWidth;
use ncnn_rust::WeightSource;
use ncnn_sys as sys;
mod advanced;

use ncnn::{alloc::Pool, CpuOption, Layer, Mat, ModelBin, Net, Options, ParamDict};

const GRAPH: &str = "7767517\n4 4\nInput a 0 1 a\nInput b 0 1 b\nBinaryOp sum 2 1 a b sum 0=0\nBinaryOp product 2 1 a b product 0=2\n";

fn native_code<T>(result: ncnn::Result<T>) -> Option<i32> {
    result.err().and_then(|error| error.native_code())
}

#[test]
fn independent_native_preferences() -> ncnn::Result<()> {
    use ncnn::OptionFlag::*;
    let legacy = Options::new()?;
    let mut native = Options::native_defaults()?;
    assert!(!legacy.flag(LightMode)?);
    assert!(native.flag(LightMode)?);
    for flag in [
        SubgroupOps,
        Int8Packed,
        Int8Storage,
        Int8Arithmetic,
        Bf16Packed,
        TensorStorage,
        WeightsInHostMemory,
        ShaderLocalMemory,
        CooperativeMatrix,
        A53A55OptimizedKernel,
        Fp16Uniform,
        Int8Uniform,
        Int16Packed,
        Int16Storage,
    ] {
        native.set_flag(flag, false)?;
        assert!(!native.flag(flag)?);
        native.set_flag(flag, true)?;
        assert!(native.flag(flag)?);
    }
    native.set_flag(Fp16Storage, false)?;
    assert!(native.flag(Fp16Arithmetic)?);
    assert!(!native.flag(Fp16Storage)?);
    let net = ncnn::NetBuilder::with_options(Options::native_defaults()?)
        .threads(1)?
        .flag(LightMode, false)?
        .load_bytes(GRAPH, &[])?;
    let detached = net.infer(
        [
            ("a", Mat::from_f32(&[1., 2.], &[2])?),
            ("b", Mat::from_f32(&[3., 4.], &[2])?),
        ],
        &["sum"],
    )?;
    drop(net);
    assert_eq!(detached[0].values, [4., 6.]);
    Ok(())
}

#[test]
fn cpu_contracts() -> ncnn::Result<()> {
    assert!(ncnn::version().contains("20261020"), "{}", ncnn::version());
    assert!(ncnn::cpu_count() > 0);
    let a = Mat::from_f32(&[1., 2., 3., 4.], &[4])?;
    let b = Mat::from_f32(&[2., 3., 4., 5.], &[4])?;
    let mut reference = [0.; 4];
    unsafe {
        assert_eq!(
            sys::ncnn_rs_reference_add(
                a.to_f32()?.as_ptr(),
                b.to_f32()?.as_ptr(),
                4,
                reference.as_mut_ptr()
            ),
            0
        );
    }
    assert_eq!(reference, [3., 5., 7., 9.]);

    let mut net = Net::new()?;
    assert!(net.load_param(ParamSource::Binary(&[])).is_err());
    assert!(net.extractor().is_err());
    let pool = Pool::new()?;
    assert!(!pool.as_raw().is_null());

    // Standalone Layer + ModelBin + ParamDict.
    let mut pd = ParamDict::new()?;
    pd.set_float(0, 0.)?;
    assert_eq!(pd.get_float(0, 1.)?, 0.);
    assert!(pd.set_int(32, 0).is_err());
    let weights = ModelBin::from_mats(&[])?;
    let mut relu = Layer::new("ReLU", Options::new()?)?;
    unsafe {
        relu.load_param(&pd)?;
        relu.load_model(weights.as_raw())?;
        relu.create_pipeline()?;
        let input = Mat::from_f32(&[-2., 0., 3.], &[3])?;
        assert_eq!(relu.forward(&input)?.to_f32()?, vec![0., 0., 3.]);
    }

    let mut fp32 = Options::new()?;
    fp32.set(CpuOption::Fp16Storage, 0)?;
    fp32.set(CpuOption::Fp16Packed, 0)?;
    fp32.set(CpuOption::Fp16Arithmetic, 0)?;
    let mut weighted = Layer::new("InnerProduct", fp32)?;
    let mut ip = ParamDict::new()?;
    ip.set_int(0, 1)?;
    ip.set_int(2, 3)?;
    let w = Mat::from_f32(&[2., 3., 4.], &[3])?;
    let weights = ModelBin::from_mats(&[&w])?;
    unsafe {
        weighted.load_param(&ip)?;
        weighted.load_model(weights.as_raw())?;
        drop(weights);
        drop(w);
        weighted.create_pipeline()?;
        assert_eq!(
            weighted
                .forward(&Mat::from_f32(&[1., 2., 3.], &[3])?)?
                .to_f32()?,
            vec![20.]
        );
    }

    // Quantized InnerProduct weights (0x000D4B38 tag).
    let mut quantized = Net::new()?;
    let mut opt = Options::new()?;
    opt.set(CpuOption::Threads, 1)?;
    quantized.configure(&opt)?;
    quantized.load_param(
        "7767517\n2 2\nInput input 0 1 input\nInnerProduct fc 1 1 input output 0=1 2=3 8=1\n",
    )?;
    let mut bytes = 0x000D4B38u32.to_le_bytes().to_vec();
    bytes.extend_from_slice(&[2, 3, 4, 0]);
    bytes.extend_from_slice(&1f32.to_le_bytes());
    bytes.extend_from_slice(&1f32.to_le_bytes());
    quantized.load_model(&bytes)?;
    let mut ex = quantized.extractor()?;
    ex.input("input", Mat::from_f32(&[1., 2., 3.], &[3])?)?;
    assert_eq!(ex.extract_owned("output")?.values, vec![20.]);

    // Bounded DataReader raw read/scan.
    let reader = ncnn::DataReader::from_bytes(&[1, 2, 3])?;
    unsafe {
        let raw = reader.as_raw();
        let mut bytes = [0u8; 4];
        assert_eq!(
            (*raw).read.unwrap()(raw, bytes.as_mut_ptr().cast(), 4),
            3,
            "a read is clamped to the bytes that remain"
        );
        assert_eq!((*raw).read.unwrap()(raw, bytes.as_mut_ptr().cast(), 1), 0);
        assert_eq!(&bytes[..3], &[1, 2, 3]);
        let text = ncnn::DataReader::from_bytes(b"12 34")?;
        let mut number = 0i32;
        assert_eq!(
            (*text.as_raw()).scan.unwrap()(
                text.as_raw(),
                c"%d".as_ptr(),
                (&mut number as *mut i32).cast()
            ),
            1,
            "the reader scans parameter text"
        );
        assert_eq!(number, 12);
    }

    // Custom layer registration and batched input handling.
    let destroyed = std::sync::atomic::AtomicUsize::new(0);
    {
        let mut custom = Net::new()?;
        unsafe {
            custom.register_custom_layer(
                "RustCopy",
                Some(create_copy),
                Some(destroy_copy),
                (&destroyed as *const std::sync::atomic::AtomicUsize)
                    .cast_mut()
                    .cast(),
            )?;
        }
        custom
            .load_param("7767517\n2 2\nInput input 0 1 input\nRustCopy copy 1 1 input output\n")?;
        custom.load_model(WeightSource::EMPTY)?;
        let mut ex = custom.extractor()?;
        ex.input("input", a.deep_clone()?)?;
        assert!(ex.extract("output", TensorWidth::Fp32).is_err());
        assert_eq!(ex.extract_owned("output")?.values, a.to_f32()?);
    }
    assert_eq!(destroyed.load(std::sync::atomic::Ordering::Relaxed), 1);
    unsafe {
        let mut custom = Net::new()?;
        custom.register_custom_layer(
            "RustCopy",
            Some(create_copy),
            Some(destroy_copy),
            (&destroyed as *const std::sync::atomic::AtomicUsize)
                .cast_mut()
                .cast(),
        )?;
        custom
            .load_param("7767517\n2 2\nInput input 0 1 input\nRustCopy copy 1 1 input output\n")?;
        custom.load_model(WeightSource::EMPTY)?;
        let raw = sys::ncnn_mat_create_1d_batch(2, 2, std::ptr::null_mut());
        for batch in 0..2 {
            let data = sys::ncnn_mat_get_batch_data(raw, batch).cast::<f32>();
            *data = batch as f32;
            *data.add(1) = 3.;
        }
        let mat = Mat::from_raw_owned(raw, true)?;
        let mut ex = custom.extractor()?;
        ex.input("input", mat.deep_clone()?)?;
        assert_eq!(ex.extract_owned("output")?.info().n, 2);
    }
    assert_eq!(destroyed.load(std::sync::atomic::Ordering::Relaxed), 2);

    callback_lifetimes()?;
    advanced::run()?;
    low_copy_outputs()?;
    Ok(())
}

fn low_copy_outputs() -> ncnn::Result<()> {
    let graph = "7767517\n4 5\nInput input 0 1 input\nSplit split 1 2 input a b\nReLU relu 1 1 a positive\nAbsVal abs 1 1 b absolute\n";
    for (light, pool, packing) in [(0, 0, 0), (1, 1, 1)] {
        let net = Net::builder()?
            .threads(1)?
            .option(CpuOption::LightMode, light)?
            .option(CpuOption::LocalPool, pool)?
            .option(CpuOption::Packing, packing)?
            .load_bytes(graph, &[])?;
        let mut ex = net.extractor()?;
        let values: Vec<f32> = (0..32)
            .map(|i| {
                if i % 2 == 0 {
                    -(i as f32) - 2.
                } else {
                    i as f32 + 2.
                }
            })
            .collect();
        let positive: Vec<f32> = values.iter().map(|v| v.max(0.)).collect();
        let absolute: Vec<f32> = values.iter().map(|v| v.abs()).collect();
        let input = Mat::from_f32(&values, &[1, 2, 16])?;
        let pointer = input.channel_f32(0)?.as_ptr();
        ex.input("input", input)?;
        {
            let view = ex.extract(0, TensorWidth::Fp32)?;
            assert_eq!(view.channel_f32(0)?.as_ptr(), pointer);
            assert_eq!(view.channel_f32(1)?, [-4., 5.]);
            assert!(view.as_f32_slice().is_err());
            assert!(view.channel_f32(16).is_err());
            assert_eq!(view.info().elempack, 1);
        }
        ex.input("input", Mat::from_f32(&values, &[1, 2, 16])?)?;
        let input_copy = ex.extract("input", TensorWidth::Fp32)?.into_mat()?;
        assert!(ex.extract("missing", TensorWidth::Fp32).is_err());
        assert!(ex.extract("invalid\0name", TensorWidth::Fp32).is_err());
        assert!(ex.extract_owned(-1).is_err());
        assert!(ex.extract_owned(i32::MAX).is_err());
        {
            let view = ex.extract("positive", TensorWidth::Fp32)?;
            let channel = view.channel_f32(0)?;
            assert!(net.extractor().is_err());
            assert_eq!(channel, &positive[..2]);
            assert_eq!(view.to_f32()?, positive);
        }
        assert_eq!(
            ex.extract("absolute", TensorWidth::Fp32)?.to_f32()?,
            absolute
        );
        {
            let other = net.extractor()?;
            assert!(ex.extract("positive", TensorWidth::Fp32).is_err());
            drop(other);
        }
        let detached = ex.extract("positive", TensorWidth::Fp32)?.into_mat()?;
        let absolute_copy = ex.extract_owned("absolute")?;
        drop(ex);
        drop(net);
        assert_eq!(detached.to_f32()?, positive);
        assert_eq!(input_copy.to_f32()?, values);
        assert_eq!(absolute_copy.values, absolute);
    }

    // Owned inputs transfer pointer without copying; raw-adopted inputs clone before submission.
    let net = Net::builder()?.threads(1)?.load_bytes(graph, &[])?;
    let owned = Mat::from_f32(&[1., 2., 3., 4.], &[4])?;
    let owned_ptr = unsafe { sys::ncnn_mat_get_data(owned.as_raw()) };
    let mut ex = net.extractor()?;
    ex.input("input", owned)?;
    unsafe {
        let mut raw = std::ptr::null_mut();
        assert_eq!(sys::ncnn_rs_extract(ex.as_raw(), 0, 1, &mut raw), 0);
        assert_eq!(sys::ncnn_mat_get_data(raw), owned_ptr);
        sys::ncnn_mat_destroy(raw);
    }
    drop(ex);

    let mut ex = net.extractor()?;
    let mut external = [1f32, -2., 3., -4.];
    let adopted = unsafe {
        Mat::from_raw_owned(
            sys::ncnn_mat_create_external_1d(4, external.as_mut_ptr().cast(), std::ptr::null_mut()),
            true,
        )?
    };
    ex.input("input", adopted)?;
    {
        let view = ex.extract("input", TensorWidth::Fp32)?;
        assert_ne!(view.as_f32_slice()?.as_ptr(), external.as_ptr());
        external.fill(99.);
        assert_eq!(view.as_f32_slice()?, [1., -2., 3., -4.]);
    }
    unsafe { ex.as_raw() };
    assert!(ex.extract("positive", TensorWidth::Fp32).is_err());
    assert_eq!(ex.extract_owned("positive")?.values, [1., 0., 3., 0.]);
    drop(ex);

    // Batched guard readback.
    {
        let mut batched = net.extractor()?;
        let input = unsafe {
            let raw = sys::ncnn_mat_create_1d_batch(2, 2, std::ptr::null_mut());
            assert!(!raw.is_null());
            for batch in 0..2 {
                let values = sys::ncnn_mat_get_batch_data(raw, batch).cast::<f32>();
                values.write(1.);
                values.add(1).write(2.);
            }
            Mat::from_raw_owned(raw, true)?
        };
        batched.input("input", input)?;
        let view = batched.extract("input", TensorWidth::Fp32)?;
        assert_eq!(view.info().n, 2);
        assert!(view.as_f32_slice().is_err());
        assert!(view.channel_f32(0).is_err());
        assert_eq!(view.to_f32()?, [1., 2., 1., 2.]);
    }

    // Raw Net::as_raw, forgotten guard, forgotten extractor, load_model_file_native, and raw
    // Options::as_raw all disable guard extraction conservatively.
    let mut ex = net.extractor()?;
    unsafe { net.as_raw() };
    assert!(matches!(
        ex.extract("positive", TensorWidth::Fp32),
        Err(ncnn::Error::Invalid(_))
    ));
    let forgotten = Net::builder()?.threads(1)?.load_bytes(graph, &[])?;
    let mut cached = forgotten.extractor()?;
    cached.input("input", Mat::from_f32(&[-1., 2.], &[2])?)?;
    std::mem::forget(cached.extract("input", TensorWidth::Fp32)?);
    assert!(forgotten.extractor().is_err());
    assert!(cached
        .input("input", Mat::from_f32(&[3., 4.], &[2])?)
        .is_err());
    assert!(cached.extract_owned("positive").is_err());
    assert!(cached.extract_into("positive", &mut Vec::new()).is_err());
    drop(cached);
    assert!(forgotten.extractor().is_err());

    let forgotten_extractor = Net::builder()?.threads(1)?.load_bytes(graph, &[])?;
    std::mem::forget(forgotten_extractor.extractor()?);
    let mut peer = forgotten_extractor.extractor()?;
    assert!(peer.extract("input", TensorWidth::Fp32).is_err());

    let mut native = Net::new()?;
    native.load_param(graph)?;
    let _ =
        unsafe { native.load_model_file_native(concat!(env!("CARGO_MANIFEST_DIR"), "/README.md")) };
    native.load_param(graph)?;
    native.load_model(WeightSource::EMPTY)?;
    assert!(matches!(
        native.extractor()?.extract("input", TensorWidth::Fp32),
        Err(ncnn::Error::Invalid(_))
    ));

    let options = Options::new()?;
    let pool = Pool::new()?;
    unsafe {
        sys::ncnn_option_set_blob_allocator(options.as_raw(), pool.as_raw());
    }
    let mut net = Net::new()?;
    net.configure(&options)?;
    net.load_param(graph)?;
    net.load_model(WeightSource::EMPTY)?;
    let mut ex = net.extractor()?;
    ex.input("input", Mat::from_f32(&[-1., 2.], &[2])?)?;
    assert!(ex.extract(0, TensorWidth::Fp32).is_err());
    assert_eq!(ex.extract_owned("positive")?.values, [0., 2.]);
    drop(ex);
    drop(net);
    drop(pool);
    Ok(())
}

unsafe extern "C" fn create_copy(_: *mut std::ffi::c_void) -> sys::ncnn_layer_t {
    let layer = sys::ncnn_layer_create();
    sys::ncnn_layer_set_one_blob_only(layer, 1);
    sys::ncnn_rs_layer_flag(layer, 1, 1, 1);
    (*layer).forward_1 = Some(copy_forward);
    layer
}
unsafe extern "C" fn destroy_copy(layer: sys::ncnn_layer_t, userdata: *mut std::ffi::c_void) {
    sys::ncnn_layer_destroy(layer);
    let count = &*userdata.cast::<std::sync::atomic::AtomicUsize>();
    count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}
unsafe extern "C" fn copy_forward(
    _: sys::ncnn_layer_t,
    input: sys::ncnn_mat_t,
    out: *mut sys::ncnn_mat_t,
    _: sys::ncnn_option_t,
) -> i32 {
    std::panic::catch_unwind(|| sys::ncnn_rs_mat_clone(input, out)).unwrap_or(-1)
}

static PIPELINE_CLEANUPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn callback_lifetimes() -> ncnn::Result<()> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    type Creator = unsafe extern "C" fn(*mut std::ffi::c_void) -> sys::ncnn_layer_t;
    let destroyed = AtomicUsize::new(0);
    let context = (&destroyed as *const AtomicUsize).cast_mut().cast();
    let input = Mat::from_f32(&[2., 5.], &[2])?;
    let graph = "7767517\n2 2\nInput input 0 1 input\nCallback callback 1 1 input output\n";
    PIPELINE_CLEANUPS.store(0, Ordering::Relaxed);
    for (creator, expected) in [
        (create_failing as Creator, -37),
        (create_panicking as Creator, -39),
        (create_pipeline_failure as Creator, -40),
    ] {
        let mut net = Net::new()?;
        unsafe {
            net.register_custom_layer("Callback", Some(creator), Some(destroy_copy), context)?;
        }
        net.load_param(graph)?;
        if expected == -40 {
            assert_eq!(native_code(net.load_model(WeightSource::EMPTY)), Some(-1));
        } else {
            net.load_model(WeightSource::EMPTY)?;
            let mut ex = net.extractor()?;
            ex.input("input", input.deep_clone()?)?;
            assert_eq!(native_code(ex.extract_owned("output")), Some(expected));
        }
    }
    assert_eq!(destroyed.load(Ordering::Relaxed), 3);
    assert_eq!(PIPELINE_CLEANUPS.load(Ordering::Relaxed), 1);
    {
        let mut layer = Layer::new("ReLU", Options::new()?)?;
        let mut parameters = ParamDict::new()?;
        parameters.set_float(0, 0.)?;
        let weights = ModelBin::from_mats(&[])?;
        unsafe {
            layer.load_param(&parameters)?;
            layer.load_model(weights.as_raw())?;
            (*layer.as_raw()).create_pipeline = Some(fail_pipeline);
            (*layer.as_raw()).destroy_pipeline = Some(count_pipeline);
            assert_eq!(native_code(layer.create_pipeline()), Some(-40));
        }
    }
    assert_eq!(PIPELINE_CLEANUPS.load(Ordering::Relaxed), 2);
    {
        let mut net = Net::new()?;
        unsafe {
            net.register_custom_layer(
                "Partial",
                Some(create_partial),
                Some(destroy_copy),
                context,
            )?;
        }
        net.load_param(
            "7767517\n3 4\nInput a 0 1 a\nInput b 0 1 b\nPartial partial 2 2 a b x y\n",
        )?;
        net.load_model(WeightSource::EMPTY)?;
        let mut ex = net.extractor()?;
        ex.input("a", input.deep_clone()?)?;
        ex.input("b", input.deep_clone()?)?;
        assert_eq!(native_code(ex.extract_owned("x")), Some(-38));
    }
    assert_eq!(destroyed.load(Ordering::Relaxed), 4);
    {
        let mut net = Net::new()?;
        unsafe {
            net.register_custom_layer("Callback", Some(create_copy), Some(destroy_copy), context)?;
        }
        assert!(net.load_param("7767517\n3 3\nInput input 0 1 input\nCallback first 1 1 input intermediate\nMissingLayer second 1 1 intermediate output\n").is_err());
    }
    assert_eq!(destroyed.load(Ordering::Relaxed), 5);
    let detached = {
        let mut net = Net::new()?;
        unsafe {
            net.register_custom_layer("Callback", Some(create_copy), Some(destroy_copy), context)?;
        }
        net.load_param("7767517\n3 3\nInput input 0 1 input\nCallback first 1 1 input intermediate\nCallback second 1 1 intermediate output\n")?;
        net.load_model(WeightSource::EMPTY)?;
        let result = {
            let mut ex = net.extractor()?;
            ex.input("input", input.deep_clone()?)?;
            unsafe {
                let clone = sys::ncnn_rs_extractor_clone(ex.as_raw());
                assert!(!clone.is_null());
                let mut raw = std::ptr::null_mut();
                assert_eq!(sys::ncnn_rs_extract(clone, 2, 0, &mut raw), 0);
                let result = Mat::from_raw_owned(raw, true)?.deep_clone()?;
                sys::ncnn_extractor_destroy(clone);
                result
            }
        };
        net.clear();
        result
    };
    assert_eq!(destroyed.load(Ordering::Relaxed), 7);
    assert_eq!(detached.to_f32()?, input.to_f32()?);
    let workers: Vec<_> = (0..2)
        .map(|worker| {
            std::thread::spawn(move || -> ncnn::Result<Vec<f32>> {
                let destroyed = AtomicUsize::new(0);
                let context = (&destroyed as *const AtomicUsize).cast_mut().cast();
                let output = {
                    let mut net = Net::new()?;
                    unsafe {
                        net.register_custom_layer(
                            "Callback",
                            Some(create_copy),
                            Some(destroy_copy),
                            context,
                        )?;
                    }
                    net.load_param(graph)?;
                    net.load_model(WeightSource::EMPTY)?;
                    let mut ex = net.extractor()?;
                    ex.input("input", Mat::from_f32(&[worker as f32, 5.], &[2])?)?;
                    ex.extract_owned("output")?.values
                };
                assert_eq!(destroyed.load(Ordering::Relaxed), 1);
                Ok(output)
            })
        })
        .collect();
    for (worker, thread) in workers.into_iter().enumerate() {
        assert_eq!(
            thread.join().expect("Callback worker completed")?,
            vec![worker as f32, 5.]
        );
    }
    Ok(())
}

unsafe extern "C" fn fail_forward(
    _: sys::ncnn_layer_t,
    _: sys::ncnn_mat_t,
    _: *mut sys::ncnn_mat_t,
    _: sys::ncnn_option_t,
) -> i32 {
    -37
}
unsafe extern "C" fn panic_forward(
    _: sys::ncnn_layer_t,
    _: sys::ncnn_mat_t,
    _: *mut sys::ncnn_mat_t,
    _: sys::ncnn_option_t,
) -> i32 {
    std::panic::catch_unwind(|| panic!("Contained custom-layer panic")).unwrap_or(-39)
}
unsafe extern "C" fn partial_forward(
    _: sys::ncnn_layer_t,
    input: *const sys::ncnn_mat_t,
    _: i32,
    output: *mut sys::ncnn_mat_t,
    _: i32,
    _: sys::ncnn_option_t,
) -> i32 {
    let result = sys::ncnn_rs_mat_clone(*input, output);
    if result != 0 {
        return result;
    }
    -38
}
unsafe extern "C" fn fail_pipeline(_: sys::ncnn_layer_t, _: sys::ncnn_option_t) -> i32 {
    -40
}
unsafe extern "C" fn count_pipeline(_: sys::ncnn_layer_t, _: sys::ncnn_option_t) -> i32 {
    PIPELINE_CLEANUPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    0
}
unsafe extern "C" fn create_failing(context: *mut std::ffi::c_void) -> sys::ncnn_layer_t {
    let layer = create_copy(context);
    (*layer).forward_1 = Some(fail_forward);
    layer
}
unsafe extern "C" fn create_panicking(context: *mut std::ffi::c_void) -> sys::ncnn_layer_t {
    let layer = create_copy(context);
    (*layer).forward_1 = Some(panic_forward);
    layer
}
unsafe extern "C" fn create_pipeline_failure(context: *mut std::ffi::c_void) -> sys::ncnn_layer_t {
    let layer = create_copy(context);
    (*layer).create_pipeline = Some(fail_pipeline);
    (*layer).destroy_pipeline = Some(count_pipeline);
    layer
}
unsafe extern "C" fn create_partial(context: *mut std::ffi::c_void) -> sys::ncnn_layer_t {
    let layer = create_copy(context);
    sys::ncnn_layer_set_one_blob_only(layer, 0);
    (*layer).forward_n = Some(partial_forward);
    layer
}
