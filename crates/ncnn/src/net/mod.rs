//! Network construction, configuration and model loading.

mod blob;
mod extractor;
mod graph;
mod output;

pub use blob::{BlobId, Endpoint};
pub use extractor::{Extractor, OutputGuard, TensorWidth};
pub use graph::{BlobInfo, LayerInfo, ShapeInfo};
pub use output::{FinalOutput, OutputRange};

use crate::{
    error::{status, status_at},
    sys, Error, Mat, Options, Result,
};
use std::{
    cell::{Cell, RefCell},
    ffi::{CStr, CString},
    marker::PhantomData,
    path::Path,
    rc::Rc,
};

use blob::BlobKind;

/// One input of a request.
///
/// The variant decides what the call does with the storage. [`Input::Owned`] transfers a tensor the
/// crate created or cloned, [`Input::Borrowed`] reads FP32 values where the caller keeps them, and
/// [`Input::View`] reads a region of an existing tensor without copying it. A borrowed entry is
/// only valid for the call that receives it, which is why [`Net::infer`] and
/// [`Net::infer_into`] bound the borrow themselves.
pub enum Input<'a> {
    /// Tensor storage this request owns.
    Owned(Mat),
    /// Unpacked FP32 values and their extents, read where the caller keeps them.
    Borrowed {
        /// Values in channel-plane order.
        values: &'a [f32],
        /// Extents in ncnn order, without the batch dimension.
        dimensions: &'a [usize],
    },
    /// A tensor sub view, which keeps no storage of its own.
    View(&'a crate::MatView<'a>),
}

impl<'a> Input<'a> {
    /// Reads FP32 values the caller keeps, without copying them.
    pub fn borrowed(values: &'a [f32], dimensions: &'a [usize]) -> Self {
        Self::Borrowed { values, dimensions }
    }
    /// Reads a tensor sub view, without copying it.
    pub fn view(view: &'a crate::MatView<'a>) -> Self {
        Self::View(view)
    }
}

impl From<Mat> for Input<'_> {
    fn from(mat: Mat) -> Self {
        Self::Owned(mat)
    }
}

impl<'a> From<(&'a [f32], &'a [usize])> for Input<'a> {
    fn from((values, dimensions): (&'a [f32], &'a [usize])) -> Self {
        Self::Borrowed { values, dimensions }
    }
}

impl<'a, 'view: 'a> From<&'a crate::MatView<'view>> for Input<'a> {
    fn from(view: &'a crate::MatView<'view>) -> Self {
        Self::View(view)
    }
}

/// Where a network reads its parameters from.
///
/// A text or binary source keeps the parameters in memory, a file source lets the native stdio
/// loader read the path, and a reader source serves an archive or an embedded asset.
pub enum ParamSource<'a> {
    /// Text parameters, starting with the `7767517` magic line.
    Text(&'a str),
    /// Parameters in the binary form `ncnn2mem` writes, which needs no text parsing.
    Binary(&'a [u8]),
    /// A file the native stdio loader opens.
    File(&'a Path),
    /// A reader that owns its bytes or file.
    Reader(&'a crate::DataReader),
}

impl<'a> ParamSource<'a> {
    fn prepare(self) -> Result<PreparedParams<'a>> {
        Ok(match self {
            Self::Text(text) => PreparedParams::Text(CString::new(text)?),
            Self::Binary(data) => PreparedParams::Binary(data),
            Self::File(path) => PreparedParams::File(utf8_path(path)?),
            Self::Reader(reader) => PreparedParams::Reader(reader),
        })
    }
}

impl<'a> From<&'a str> for ParamSource<'a> {
    fn from(text: &'a str) -> Self {
        Self::Text(text)
    }
}

impl<'a> From<&'a [u8]> for ParamSource<'a> {
    fn from(data: &'a [u8]) -> Self {
        Self::Binary(data)
    }
}

impl<'a> From<&'a Path> for ParamSource<'a> {
    fn from(path: &'a Path) -> Self {
        Self::File(path)
    }
}

impl<'a> From<&'a std::path::PathBuf> for ParamSource<'a> {
    fn from(path: &'a std::path::PathBuf) -> Self {
        Self::File(path)
    }
}

impl<'a> From<&'a crate::DataReader> for ParamSource<'a> {
    fn from(reader: &'a crate::DataReader) -> Self {
        Self::Reader(reader)
    }
}

/// Where a network reads its weights from.
///
/// Weights have no text form, so a string source names a file.
pub enum WeightSource<'a> {
    /// Weight bytes in declaration order.
    Bytes(&'a [u8]),
    /// A file the native stdio loader opens.
    File(&'a Path),
    /// A reader that owns its bytes or file.
    Reader(&'a crate::DataReader),
}

impl WeightSource<'_> {
    /// No weights, which is what a graph whose layers need none loads.
    pub const EMPTY: WeightSource<'static> = WeightSource::Bytes(&[]);
}

impl<'a> WeightSource<'a> {
    fn prepare(self) -> Result<PreparedWeights<'a>> {
        Ok(match self {
            Self::Bytes(data) => PreparedWeights::Bytes(data),
            Self::File(path) => PreparedWeights::File(utf8_path(path)?),
            Self::Reader(reader) => PreparedWeights::Reader(reader),
        })
    }
}

impl<'a> From<&'a [u8]> for WeightSource<'a> {
    fn from(data: &'a [u8]) -> Self {
        Self::Bytes(data)
    }
}

impl<'a> From<&'a Vec<u8>> for WeightSource<'a> {
    fn from(data: &'a Vec<u8>) -> Self {
        Self::Bytes(data)
    }
}

impl<'a> From<&'a Path> for WeightSource<'a> {
    fn from(path: &'a Path) -> Self {
        Self::File(path)
    }
}

impl<'a> From<&'a std::path::PathBuf> for WeightSource<'a> {
    fn from(path: &'a std::path::PathBuf) -> Self {
        Self::File(path)
    }
}

impl<'a> From<&'a str> for WeightSource<'a> {
    fn from(path: &'a str) -> Self {
        Self::File(Path::new(path))
    }
}

impl<'a> From<&'a crate::DataReader> for WeightSource<'a> {
    fn from(reader: &'a crate::DataReader) -> Self {
        Self::Reader(reader)
    }
}

enum PreparedParams<'a> {
    Text(CString),
    Binary(&'a [u8]),
    File(CString),
    Reader(&'a crate::DataReader),
}

enum PreparedWeights<'a> {
    Bytes(&'a [u8]),
    File(CString),
    Reader(&'a crate::DataReader),
}

/// Converts a filesystem path into the UTF-8 form the native loaders accept.
fn utf8_path(path: &Path) -> Result<CString> {
    let text = path
        .to_str()
        .ok_or_else(|| Error::invalid("The native loader needs a UTF-8 path"))?;
    Ok(CString::new(text)?)
}

/// Refuses light mode for a graph that reads one blob from more than one layer.
///
/// Light mode releases a bottom blob after its first consumer, and the producing layer cannot refill
/// it, so such a graph returns wrong values instead of failing. The check runs when a request starts,
/// which is the first point that knows both the graph and the option.
pub(crate) fn reject_light_mode(net: &Net) -> Result<()> {
    let Some(blob) = net.first_shared_blob()? else {
        return Ok(());
    };
    Err(Error::invalid(format!(
        "Light mode cannot run this graph: blob `{blob}` feeds more than one layer, and light mode releases a bottom blob after its first consumer; keep light mode off or add an explicit Split layer"
    )))
}

/// Low-copy eligibility shared by a network and the extractors created from it.
pub(crate) struct GuardState {
    pub(crate) low_copy: Cell<bool>,
    pub(crate) extractors: Cell<usize>,
    pub(crate) output_borrowed: Cell<bool>,
}

impl GuardState {
    fn new() -> Self {
        Self {
            low_copy: Cell::new(true),
            extractors: Cell::new(0),
            output_borrowed: Cell::new(false),
        }
    }
}

/// A network configured before its first parameter load.
///
/// ```compile_fail
/// let mut net = ncnn_rust::Net::new().unwrap();
/// let mut ex = net.extractor().unwrap();
/// net.clear();
/// ex.extract("output", ncnn_rust::TensorWidth::Fp32).unwrap();
/// ```
///
/// # Thread affinity
///
/// A network, its extractors and the tensors they exchange belong to one thread. Native blob and
/// device state is thread-affine, so `Net` is neither `Send` nor `Sync`; parallel work creates one
/// network per thread and shares only the input bytes. `Arc<Net>` therefore needs one network per
/// worker rather than a shared one.
pub struct Net {
    pub(crate) raw: sys::ncnn_net_t,
    loaded: bool,
    pub(crate) ready: bool,
    custom_names: Vec<CString>,
    pub(crate) graph: Rc<()>,
    pub(crate) guard: GuardState,
    #[cfg(feature = "vulkan")]
    device: Option<crate::gpu::Device>,
    /// Blobs more than one layer reads, computed once per load.
    ///
    /// Light mode releases a bottom blob after its first consumer, so a graph that reads the same
    /// blob twice cannot run that way. The list is filled on first use and dropped by `clear`.
    shared_blobs: RefCell<Option<Vec<String>>>,
    /// Exposed input and output blob indices, computed once per load.
    exposed_endpoints: RefCell<Option<(Vec<i32>, Vec<i32>)>>,
    /// Pools the network installed through [`NetBuilder::reuse_blob_memory`].
    ///
    /// The native option block stores the allocator handles without owning them, and the native
    /// network frees its blobs through them while it is destroyed, so these fields outlive `raw`:
    /// the explicit `Drop` impl runs first and the fields drop afterwards.
    pools: Option<NetPools>,
    custom_blob_allocator: bool,
    light_mode: bool,
    _thread: PhantomData<Rc<()>>,
}
/// Holds the pools a network installed through [`NetBuilder::reuse_blob_memory`].
///
/// The fields are read only by their destructors, which run after the native network is destroyed.
#[allow(dead_code, reason = "held for its destructor order")]
struct NetPools {
    blob: crate::alloc::Pool,
    workspace: crate::alloc::Pool,
}
/// Keeps borrowed input wrappers alive for one request without heap allocation for 0–1 inputs.
enum BorrowedStorage {
    None,
    One(Mat),
    Many(Vec<Mat>),
}
impl BorrowedStorage {
    fn push(&mut self, mat: Mat) {
        match std::mem::replace(self, Self::None) {
            Self::None => *self = Self::One(mat),
            Self::One(first) => *self = Self::Many(vec![first, mat]),
            Self::Many(mut list) => {
                list.push(mat);
                *self = Self::Many(list);
            }
        }
    }
}
/// Configures a network and loads its model in one expression.
///
/// Each method changes one field and returns the builder, so a rejected value surfaces before any
/// model is read. [`load_files`](Self::load_files) and [`load_bytes`](Self::load_bytes) consume the
/// builder and return a [`Net`] whose options were applied through [`Net::configure`].
///
/// [`Net::builder`] starts from [`Options::new`], which disables light mode. Use
/// [`with_options`](Self::with_options) with [`Options::native_defaults`] to keep the native preset
/// instead.
pub struct NetBuilder {
    options: Options,
    #[cfg(feature = "vulkan")]
    device: Option<crate::gpu::Device>,
    pools: Option<NetPools>,
}
impl NetBuilder {
    /// Selects Vulkan for the network this builder creates.
    ///
    /// The device is retained for the network's lifetime and has to be selected before parameters
    /// load, which is why the builder offers it here. ncnn keeps per-layer CPU fallback, so this
    /// selects a backend rather than guaranteeing GPU placement. FP32 output guards become
    /// unavailable on a device network; [`Extractor::extract`](crate::Extractor::extract) with
    /// [`TensorWidth::Stored`]
    /// and [`Net::infer_stored`] still serve it.
    #[cfg(feature = "vulkan")]
    pub fn vulkan(mut self, device: crate::gpu::Device) -> Self {
        self.device = Some(device);
        self
    }
    fn configured_net(mut self) -> Result<Net> {
        let mut net = Net::new()?;
        net.configure(&self.options)?;
        #[cfg(feature = "vulkan")]
        if let Some(device) = self.device.take() {
            net.set_vulkan_device(device)?;
        }
        net.pools = self.pools.take();
        Ok(net)
    }
    /// Reuses the memory of intermediate tensors across requests.
    ///
    /// The builder creates one native pool allocator for intermediate blobs and one for layer
    /// workspace, attaches both to the option block before parameters load, and hands them to the
    /// network, which outlives them. Every extractor of the network then takes its scratch memory
    /// from those pools, so a request stops allocating and freeing intermediate tensors through the
    /// process heap. The pools keep the largest blocks they served for as long as the network
    /// lives, which is the memory the retained set grows by.
    ///
    /// This is the lever for hosts whose heap is slow at the allocate-and-free of an output-sized
    /// buffer; `docs/performance.md` records the measured effect. It is independent of
    /// [`heap::retain_pages`](crate::heap::retain_pages), which is about the pages of a buffer the
    /// caller allocates.
    pub fn reuse_blob_memory(mut self) -> Result<Self> {
        let blob = crate::alloc::Pool::new()?;
        let workspace = crate::alloc::Pool::new()?;
        // SAFETY: the two pools move into the network built from this option block, which is the
        // only network that uses them, and they outlive its native handle. A fresh pair per builder
        // keeps the pools exclusive to one network.
        unsafe {
            self.options.set_blob_allocator(&blob)?;
            self.options.set_workspace_allocator(&workspace)?;
        }
        self.pools = Some(NetPools { blob, workspace });
        Ok(self)
    }
    /// Starts from the supplied options; subsequent flags override only their field.
    /// Use `Options::native_defaults()` explicitly for the native preset.
    pub fn with_options(options: Options) -> Self {
        Self {
            options,
            #[cfg(feature = "vulkan")]
            device: None,
            pools: None,
        }
    }
    /// Overrides one boolean option and keeps every other field.
    pub fn flag(mut self, flag: crate::OptionFlag, enabled: bool) -> Result<Self> {
        self.options.set_flag(flag, enabled)?;
        Ok(self)
    }
    /// Overrides one integer option after validating its range.
    ///
    /// [`CpuOption::Threads`](crate::CpuOption::Threads) must be positive,
    /// [`CpuOption::FlushDenormals`](crate::CpuOption::FlushDenormals) stays within `0..=3`,
    /// [`CpuOption::OpenmpBlocktime`](crate::CpuOption::OpenmpBlocktime) and
    /// [`CpuOption::KvCacheSequenceHint`](crate::CpuOption::KvCacheSequenceHint) accept `0`, and
    /// other keys accept `0` or `1`. Anything else returns [`Error::Invalid`].
    pub fn option(mut self, key: crate::CpuOption, value: i32) -> Result<Self> {
        self.options.set(key, value)?;
        Ok(self)
    }
    /// Sets [`CpuOption::Threads`](crate::CpuOption::Threads), the native worker count.
    ///
    /// A count of zero returns [`Error::Invalid`]; one thread runs the graph without native
    /// workers, which is the setting the conformance suite uses.
    pub fn threads(self, count: usize) -> Result<Self> {
        let count = i32::try_from(count)
            .map_err(|_| Error::invalid("Thread count exceeds native range"))?;
        self.option(crate::CpuOption::Threads, count)
    }
    /// Loads text parameters and weights from files.
    ///
    /// The parameter file is the text form that begins with the `7767517` magic line. ncnn reads
    /// each layer's weights in declaration order, so the two files must come from the same model.
    /// A graph without weight layers accepts an empty weights file.
    pub fn load_files(
        self,
        parameters: impl AsRef<Path>,
        weights: impl AsRef<Path>,
    ) -> Result<Net> {
        let mut net = self.configured_net()?;
        net.load_param(ParamSource::File(parameters.as_ref()))?;
        net.load_model(WeightSource::File(weights.as_ref()))?;
        Ok(net)
    }
    /// Loads text parameters and weights from memory.
    ///
    /// `parameters` is the text form, not the binary form. Pass `&[]` for a graph whose layers
    /// carry no weights. On an existing network, [`Net::load_param`] followed by
    /// [`Net::load_model`] performs the same sequence.
    pub fn load_bytes(self, parameters: &str, weights: &[u8]) -> Result<Net> {
        let mut net = self.configured_net()?;
        net.load_param(parameters)?;
        net.load_model(weights)?;
        Ok(net)
    }
}

impl Net {
    /// Selects a Vulkan device before loading, retaining native per-layer CPU fallback.
    /// Guarded outputs are unavailable for this backend; validated buffer extraction is supported.
    #[cfg(feature = "vulkan")]
    pub fn set_vulkan_device(&mut self, device: crate::gpu::Device) -> Result<()> {
        if self.loaded {
            return Err(Error::invalid(
                "Select the backend before loading parameters",
            ));
        }
        unsafe {
            status(sys::ncnn_rs_net_vulkan(self.raw, device.index()))?;
        }
        self.device = Some(device);
        self.guard.low_copy.set(false);
        Ok(())
    }
    /// Returns the selected device, not a guarantee that every layer executes on it.
    #[cfg(feature = "vulkan")]
    pub fn vulkan_device(&self) -> Option<&crate::gpu::Device> {
        self.device.as_ref()
    }
    /// Reports whether a device was selected, independent of the enabled features.
    pub(crate) fn has_device(&self) -> bool {
        #[cfg(feature = "vulkan")]
        {
            self.device.is_some()
        }
        #[cfg(not(feature = "vulkan"))]
        {
            false
        }
    }
    /// Starts a builder with default options.
    pub fn builder() -> Result<NetBuilder> {
        Ok(NetBuilder {
            options: Options::new()?,
            #[cfg(feature = "vulkan")]
            device: None,
            pools: None,
        })
    }
    /// Reports whether the network takes intermediate-tensor memory from its own pools.
    ///
    /// [`NetBuilder::reuse_blob_memory`] installs the pools; a network built any other way reports
    /// `false` and allocates that memory through the process heap.
    pub fn reuses_blob_memory(&self) -> bool {
        self.pools.is_some()
    }
    pub(crate) fn has_custom_blob_allocator(&self) -> bool {
        self.custom_blob_allocator
    }
    /// Borrows the layer the loaded graph holds at `index`.
    ///
    /// [`layers`](Self::layers) describes the same layer without handing out a handle. The returned
    /// [`GraphLayer`](crate::GraphLayer) owns the C handle and lets the layer reach the raw module,
    /// which is where the support flags, the userdata and the weight loading of a layer live. The
    /// native layer itself belongs to this network and stays valid until the graph is cleared or
    /// reloaded, so the borrow ends before either happens.
    pub fn layer_handle(&self, index: usize) -> Result<crate::GraphLayer<'_>> {
        let index =
            i32::try_from(index).map_err(|_| Error::invalid("Layer index exceeds native range"))?;
        // The adapter allocates a handle around the layer this network owns; the guard releases
        // that handle and leaves the layer alone.
        let raw = unsafe { sys::ncnn_rs_net_layer(self.raw, index) };
        if raw.is_null() {
            return Err(Error::invalid("Layer index is outside the loaded graph"));
        }
        Ok(crate::GraphLayer::borrowed(raw))
    }
    /// Runs one request and returns validated, independently owned final buffers.
    ///
    /// Each entry pairs a name with an [`Input`]: tensor storage this call owns, FP32 values the
    /// caller keeps, or a tensor sub view. A borrowed entry is read where it lives, and the borrow
    /// covers the whole call, which is what makes the zero-copy input path safe. Every output is
    /// converted to FP32, so a network that returns quantized storage needs
    /// [`infer_stored`](Self::infer_stored) instead.
    ///
    /// Every request allocates the output vector and frees it again, which is the largest cost of
    /// this form on a host whose heap returns freed pages to the kernel.
    /// [`infer_into`](Self::infer_into) writes into a caller buffer instead and allocates no data
    /// buffer, and [`crate::heap::retain_pages`] keeps the freed pages mapped on glibc Linux.
    ///
    /// The native network allocates its intermediate tensors per request as well.
    /// [`NetBuilder::reuse_blob_memory`] gives those tensors a pool the network owns, which removes
    /// that allocation on every host.
    ///
    /// ```
    /// let net = ncnn_rust::Net::builder()?.threads(1)?.load_bytes(
    ///     "7767517\n2 2\nInput input 0 1 input\nReLU relu 1 1 input output\n",
    ///     &[],
    /// )?;
    /// let outputs = net.infer(
    ///     [("input", ncnn_rust::Mat::from_f32(&[-1.0, 2.0], &[2])?)],
    ///     &["output"],
    /// )?;
    /// assert_eq!(outputs[0].values, [0.0, 2.0]);
    /// # Ok::<(), ncnn_rust::Error>(())
    /// ```
    pub fn infer<'a>(
        &self,
        inputs: impl IntoIterator<Item = (impl AsRef<str>, impl Into<Input<'a>>)>,
        outputs: &[&str],
    ) -> Result<Vec<FinalOutput>> {
        let mut extractor = self.extractor()?;
        let _storage = self.submit_inputs(&mut extractor, inputs)?;
        outputs
            .iter()
            .map(|name| extractor.extract_owned(Endpoint::Name(name)))
            .collect()
    }
    /// Runs one request and returns stored storage with the metadata of each output.
    ///
    /// The element width of every output is preserved, so a quantized model is readable through
    /// [`Mat::to_f32_typed`](crate::Mat::to_f32_typed) or [`Mat::to_i8`](crate::Mat::to_i8).
    pub fn infer_stored<'a>(
        &self,
        inputs: impl IntoIterator<Item = (impl AsRef<str>, impl Into<Input<'a>>)>,
        outputs: &[&str],
    ) -> Result<Vec<(crate::TensorInfo, Mat)>> {
        let mut extractor = self.extractor()?;
        let _storage = self.submit_inputs(&mut extractor, inputs)?;
        outputs
            .iter()
            .map(|name| {
                let mat = extractor.extract_mat(Endpoint::Name(name), TensorWidth::Stored)?;
                let info = mat.info();
                Ok((info, mat))
            })
            .collect()
    }
    /// Replaces a caller-owned vector with concatenated outputs in name order.
    ///
    /// Returned metadata identifies every output range. Input failure preserves the vector;
    /// extraction failure leaves only completed output values.
    ///
    /// A borrowed entry is read where the caller keeps it, so a steady-state loop allocates no data
    /// buffer on either side: the input needs no copy and the output reuses this vector. Light mode
    /// rejects a borrowed input, because the native forward path reads a storage refcount that an
    /// external tensor does not carry.
    pub fn infer_into<'a>(
        &self,
        inputs: impl IntoIterator<Item = (impl AsRef<str>, impl Into<Input<'a>>)>,
        outputs: &[&str],
        buffer: &mut Vec<f32>,
    ) -> Result<Vec<OutputRange>> {
        let mut extractor = self.extractor()?;
        let _storage = self.submit_inputs(&mut extractor, inputs)?;
        buffer.clear();
        let mut ranges = Vec::with_capacity(outputs.len());
        for name in outputs {
            let start = buffer.len();
            let info = extractor.extract_into(Endpoint::Name(name), buffer)?;
            ranges.push(OutputRange {
                name: (*name).to_owned(),
                info,
                values: start..buffer.len(),
            });
        }
        Ok(ranges)
    }
    /// Submits every input and keeps the storage the extractions still read.
    fn submit_inputs<'a>(
        &self,
        extractor: &mut Extractor<'_>,
        inputs: impl IntoIterator<Item = (impl AsRef<str>, impl Into<Input<'a>>)>,
    ) -> Result<BorrowedStorage> {
        let mut storage = BorrowedStorage::None;
        for (name, input) in inputs {
            let name = Endpoint::Name(name.as_ref());
            match input.into() {
                Input::Owned(mat) => extractor.input(name, mat)?,
                Input::Borrowed { values, dimensions } => {
                    // SAFETY: `values` outlives this call, and the tensor joins `storage`, which
                    // the caller holds until every extraction has finished.
                    let mat = unsafe { Mat::from_external(values, dimensions)? };
                    // SAFETY: the tensor stays reachable through `storage` for the request.
                    unsafe { extractor.input_borrowed(name, &mat)? };
                    storage.push(mat);
                }
                Input::View(view) => {
                    // SAFETY: the view borrows its source for the whole call, and the extractor is
                    // dropped before this function returns.
                    unsafe { extractor.input_borrowed(name, view.as_mat())? };
                }
            }
        }
        Ok(storage)
    }
    /// Creates an empty network with default options.
    ///
    /// The network holds no graph until parameters load. [`Net::builder`] wraps this call and the
    /// configuration steps, which keeps a failure in one expression.
    pub fn new() -> Result<Self> {
        let options = Options::new()?;
        let raw = unsafe { sys::ncnn_net_create() };
        if raw.is_null() {
            return Err(Error::Native(-100));
        }
        unsafe {
            sys::ncnn_net_set_option(raw, options.raw);
        }
        Ok(Self {
            raw,
            loaded: false,
            ready: false,
            custom_names: Vec::new(),
            graph: Rc::new(()),
            guard: GuardState::new(),
            #[cfg(feature = "vulkan")]
            device: None,
            shared_blobs: RefCell::new(None),
            exposed_endpoints: RefCell::new(None),
            pools: None,
            custom_blob_allocator: false,
            light_mode: false,
            _thread: PhantomData,
        })
    }
    /// Applies an option set to a network that has not loaded parameters.
    ///
    /// The call copies the option block, so later writes to `options` do not reach this network.
    /// Vulkan compute is forced off here because device selection goes through
    /// `set_vulkan_device`, which retains the device object. A network that already selected a
    /// device keeps it. Returns [`Error::Invalid`] once parameters have loaded.
    pub fn configure(&mut self, options: &Options) -> Result<()> {
        if self.loaded {
            return Err(Error::invalid("Configure before loading parameters"));
        }
        unsafe {
            sys::ncnn_net_set_option(self.raw, options.raw);
            // Safe Vulkan selection always requires a retained Device below.
            sys::ncnn_option_set_use_vulkan_compute(sys::ncnn_net_get_option(self.raw), 0);
        }
        #[cfg(feature = "vulkan")]
        if let Some(device) = &self.device {
            unsafe {
                status(sys::ncnn_rs_net_vulkan(self.raw, device.index()))?;
            }
        }
        self.guard
            .low_copy
            .set(self.guard.low_copy.get() && options.low_copy.get());
        self.custom_blob_allocator = options.custom_blob_allocator.get();
        self.light_mode = options.get(crate::CpuOption::LightMode)? != 0;
        Ok(())
    }
    /// Replaces the graph from parameter data, a file or a reader.
    ///
    /// [`ParamSource::Text`] begins with the `7767517` magic line and [`ParamSource::Binary`] carries
    /// the form `ncnn2mem` writes, which avoids parsing text at start-up. Loading releases the
    /// previous layers, weights and cached blobs first, and a failure leaves the network empty
    /// instead of partially loaded, so weights load again before the next extractor. Weights load
    /// afterwards through [`load_model`](Self::load_model), or in the same call through
    /// [`load`](Self::load).
    ///
    /// Loading needs mutable access, which keeps live extractors and resolved endpoints out of the
    /// replaced graph.
    pub fn load_param<'a>(&mut self, source: impl Into<ParamSource<'a>>) -> Result<()> {
        // A source that cannot be prepared, such as text with an interior null, leaves the loaded
        // graph alone.
        let prepared = source.into().prepare()?;
        self.clear();
        let result = unsafe {
            match prepared {
                PreparedParams::Text(text) => status_at(
                    "load parameters",
                    sys::ncnn_net_load_param_memory(self.raw, text.as_ptr()),
                ),
                PreparedParams::Binary(data) => status_at(
                    "load parameters",
                    sys::ncnn_rs_load_bytes(self.raw, data.as_ptr(), data.len(), 0),
                ),
                PreparedParams::File(path) => status_at(
                    "load parameters",
                    sys::ncnn_rs_net_load_file(self.raw, path.as_ptr(), 0, 0),
                ),
                PreparedParams::Reader(reader) => status_at(
                    "load parameters",
                    sys::ncnn_net_load_param_datareader(self.raw, reader.as_raw()),
                ),
            }
        };
        self.loaded = result.is_ok();
        if result.is_err() {
            self.clear();
        }
        result
    }
    /// Loads weights for the current parameters, once.
    ///
    /// ncnn reads each layer's weights in declaration order, so the source has to match the loaded
    /// parameters. Reload parameters before loading different weights. Detached outputs keep their
    /// own storage after a later reload; borrowed ones do not, which the mutable borrow already
    /// prevents.
    ///
    /// A file source keeps the weights out of Rust memory, so the peak allocation stays at the
    /// per-layer copies ncnn keeps. [`load_model_file_native`](Self::load_model_file_native)
    /// additionally maps the file instead of reading it.
    pub fn load_model<'a>(&mut self, source: impl Into<WeightSource<'a>>) -> Result<()> {
        if !self.loaded || self.ready {
            return Err(Error::invalid(
                "Load parameters before loading weights once",
            ));
        }
        let prepared = source.into().prepare()?;
        let result = unsafe {
            match prepared {
                PreparedWeights::Bytes(data) => status_at(
                    "load weights",
                    sys::ncnn_rs_load_bytes(self.raw, data.as_ptr(), data.len(), 1),
                ),
                PreparedWeights::File(path) => status_at(
                    "load weights",
                    sys::ncnn_rs_net_load_file(self.raw, path.as_ptr(), 1, 0),
                ),
                PreparedWeights::Reader(reader) => status_at(
                    "load weights",
                    sys::ncnn_net_load_model_datareader(self.raw, reader.as_raw()),
                ),
            }
        };
        self.ready = result.is_ok();
        if result.is_err() {
            self.clear();
        }
        result
    }
    /// Loads parameters and weights in one call.
    ///
    /// This is the two-stage pair above without the intermediate state: the call either leaves a
    /// network that can extract or an empty one, and it is what [`NetBuilder`] uses.
    pub fn load<'a>(
        &mut self,
        params: impl Into<ParamSource<'a>>,
        weights: impl Into<WeightSource<'a>>,
    ) -> Result<()> {
        self.load_param(params)?;
        self.load_model(weights)
    }
    /// Loads weights through the native path API, including configured memory mapping.
    ///
    /// # Safety
    /// The model file's contents and length remain unchanged until the network is
    /// cleared or destroyed when mapped loading is enabled. This advanced loading
    /// path permanently disables low-copy output guards for the network.
    pub unsafe fn load_model_file_native(&mut self, path: impl AsRef<Path>) -> Result<()> {
        if !self.loaded || self.ready {
            return Err(Error::invalid(
                "Load parameters before loading weights once",
            ));
        }
        self.guard.low_copy.set(false);
        #[cfg(unix)]
        let code = {
            use std::os::unix::ffi::OsStrExt;
            let path = CString::new(path.as_ref().as_os_str().as_bytes())?;
            sys::ncnn_net_load_model(self.raw, path.as_ptr())
        };
        #[cfg(windows)]
        let code = {
            use std::os::windows::ffi::OsStrExt;
            let mut path: Vec<u16> = path.as_ref().as_os_str().encode_wide().collect();
            if path.contains(&0) {
                return Err(Error::invalid("Path contains a null character"));
            }
            path.push(0);
            sys::ncnn_net_load_model_w(self.raw, path.as_ptr())
        };
        let result = status(code);
        self.ready = result.is_ok();
        if result.is_err() {
            self.clear();
        }
        result
    }
    /// Releases every layer, weight and cached blob.
    ///
    /// Options and the device selection survive; loading parameters again rebuilds the graph and
    /// weights must load again before extraction. Existing extractors and resolved endpoints have
    /// to be dropped first, which the mutable borrow enforces, and a token from the cleared graph
    /// is rejected rather than resolving to a new blob.
    pub fn clear(&mut self) {
        self.graph = Rc::new(());
        unsafe {
            sys::ncnn_net_clear(self.raw);
        }
        self.loaded = false;
        self.ready = false;
        *self.shared_blobs.borrow_mut() = None;
        *self.exposed_endpoints.borrow_mut() = None;
    }
    pub(crate) fn is_exposed_index(&self, index: i32, input: bool) -> Result<bool> {
        if !self.ready {
            return Err(Error::invalid(
                "Load the graph and weights before using blob indices",
            ));
        }
        if index < 0 {
            return Ok(false);
        }
        if self.exposed_endpoints.borrow().is_none() {
            let input_count = unsafe { sys::ncnn_net_get_input_count(self.raw) }.max(0);
            let mut inputs = Vec::with_capacity(input_count as usize);
            for slot in 0..input_count {
                inputs.push(unsafe { sys::ncnn_net_get_input_index(self.raw, slot) });
            }
            let output_count = unsafe { sys::ncnn_net_get_output_count(self.raw) }.max(0);
            let mut outputs = Vec::with_capacity(output_count as usize);
            for slot in 0..output_count {
                outputs.push(unsafe { sys::ncnn_net_get_output_index(self.raw, slot) });
            }
            *self.exposed_endpoints.borrow_mut() = Some((inputs, outputs));
        }
        let cache = self.exposed_endpoints.borrow();
        let (inputs, outputs) = cache.as_ref().expect("populated above");
        Ok(inputs.contains(&index) || (!input && outputs.contains(&index)))
    }
    /// Resolves an exposed graph input or output without retaining a CString.
    ///
    /// Resolution needs the loaded weights, because ncnn exposes its endpoint list only after the
    /// graph is ready. Intermediate blobs are deliberately outside this boundary: extracting one
    /// would depend on the layers between it and the outputs. The returned [`BlobId`] belongs to
    /// this graph and stops resolving after a reload.
    pub fn resolve_blob(&self, name: &str) -> Result<BlobId> {
        if !self.ready {
            return Err(Error::invalid(
                "Load the graph and weights before resolving blobs",
            ));
        }
        let mut input_index = None;
        let input_count = unsafe { sys::ncnn_net_get_input_count(self.raw) };
        for slot in 0..input_count {
            let ptr = unsafe { sys::ncnn_net_get_input_name(self.raw, slot) };
            if !ptr.is_null() && unsafe { CStr::from_ptr(ptr) }.to_bytes() == name.as_bytes() {
                let index = unsafe { sys::ncnn_net_get_input_index(self.raw, slot) };
                if index >= 0 {
                    input_index = Some(index);
                    break;
                }
            }
        }
        let mut output_index = None;
        let output_count = unsafe { sys::ncnn_net_get_output_count(self.raw) };
        for slot in 0..output_count {
            let ptr = unsafe { sys::ncnn_net_get_output_name(self.raw, slot) };
            if !ptr.is_null() && unsafe { CStr::from_ptr(ptr) }.to_bytes() == name.as_bytes() {
                let index = unsafe { sys::ncnn_net_get_output_index(self.raw, slot) };
                if index >= 0 {
                    output_index = Some(index);
                    break;
                }
            }
        }
        match (input_index, output_index) {
            (Some(index), Some(out)) if index == out => {
                Ok(BlobId::new(self.graph.clone(), index, BlobKind::Both))
            }
            (Some(index), _) => Ok(BlobId::new(self.graph.clone(), index, BlobKind::Input)),
            (None, Some(index)) => Ok(BlobId::new(self.graph.clone(), index, BlobKind::Output)),
            (None, None) => Err(Error::invalid("Unknown graph input or output")),
        }
    }
    /// Returns the effective value of one option on this network.
    ///
    /// The read comes from the native option block the net actually uses, so it reflects what ncnn
    /// applied rather than what a builder requested.
    pub fn option(&self, key: crate::CpuOption) -> Result<i32> {
        let option = unsafe { sys::ncnn_net_get_option(self.raw) };
        let mut value = 0;
        unsafe { status(sys::ncnn_rs_option_get(option, key as i32, &mut value))? };
        Ok(value)
    }
    /// Registers a native custom-layer factory for a layer type index.
    ///
    /// Models produced by custom-layer tooling can carry the index instead of the type name, and
    /// ncnn resolves those through this table. Registration must happen before parameters load, and
    /// ncnn records the factory without validating the index: a model that requests the index
    /// builds the layer, and no other model is affected.
    ///
    /// # Safety
    ///
    /// The creator must return a layer whose layout matches the index it is registered for, and
    /// both callbacks keep the native lifecycle rules that
    /// [`register_custom_layer`](Self::register_custom_layer) documents.
    pub unsafe fn register_custom_layer_by_typeindex(
        &mut self,
        typeindex: i32,
        creator: sys::ncnn_layer_creator_t,
        destroyer: sys::ncnn_layer_destroyer_t,
        userdata: *mut std::ffi::c_void,
    ) -> Result<()> {
        if self.loaded || creator.is_none() || destroyer.is_none() {
            return Err(Error::invalid(
                "Register complete factories before loading parameters",
            ));
        }
        self.guard.low_copy.set(false);
        sys::ncnn_net_register_custom_layer_by_typeindex(
            self.raw, typeindex, creator, destroyer, userdata,
        );
        Ok(())
    }
    /// Returns the input blob names in graph order.
    ///
    /// An entry without a name is reported as an empty string.
    pub fn input_names(&self) -> Vec<String> {
        self.endpoint_names(false)
    }
    /// Returns the output blob names in graph order.
    ///
    /// An entry without a name is reported as an empty string.
    pub fn output_names(&self) -> Vec<String> {
        self.endpoint_names(true)
    }
    fn endpoint_names(&self, output: bool) -> Vec<String> {
        unsafe {
            let count = if output {
                sys::ncnn_net_get_output_count(self.raw)
            } else {
                sys::ncnn_net_get_input_count(self.raw)
            };
            (0..count)
                .map(|i| {
                    let p = if output {
                        sys::ncnn_net_get_output_name(self.raw, i)
                    } else {
                        sys::ncnn_net_get_input_name(self.raw, i)
                    };
                    if p.is_null() {
                        String::new()
                    } else {
                        CStr::from_ptr(p).to_string_lossy().into_owned()
                    }
                })
                .collect()
        }
    }
    /// Creates a fresh native inference cache for one request path.
    ///
    /// The handle restarts itself when a request already ran, so one extractor serves repeated
    /// requests without returning a cached answer. A changed input shape still needs a new
    /// extractor when the graph was loaded for one shape. The call needs loaded weights, and a live
    /// scoped output reserves the network, so create the next extractor after dropping the previous
    /// guard. A network whose options enable light mode is refused while the graph reads one blob
    /// from two layers, see [`shared_blobs`](Self::shared_blobs).
    pub fn extractor(&self) -> Result<Extractor<'_>> {
        if self.guard.output_borrowed.get() {
            return Err(Error::invalid("A scoped output reserves this network"));
        }
        if !self.ready {
            return Err(Error::invalid(
                "Load parameters and weights before extraction",
            ));
        }
        let net_light_mode = if self.guard.low_copy.get() {
            self.light_mode
        } else {
            self.option(crate::CpuOption::LightMode)? != 0
        };
        if net_light_mode {
            reject_light_mode(self)?;
        }
        let raw = unsafe { sys::ncnn_extractor_create(self.raw) };
        if raw.is_null() {
            return Err(Error::Native(-100));
        }
        self.guard.extractors.set(self.guard.extractors.get() + 1);
        Ok(Extractor {
            raw,
            _net: self,
            low_copy: Cell::new(true),
            extracted: Cell::new(false),
            continuation: Cell::new(false),
            borrowed_input: Cell::new(false),
            light_mode: None,
            net_light_mode,
            blob_allocator: None,
            workspace_allocator: None,
            kvcache_allocator: None,
            kvcache_hint: None,
        })
    }
    /// Registers an advanced native custom-layer factory before loading parameters.
    ///
    /// A factory registered for a built-in type index runs instead of that built-in
    /// implementation, which is how a caller replaces one; ncnn consults custom factories before it
    /// falls back to its own table.
    ///
    /// # Safety
    /// Callbacks and userdata must remain valid until this network is destroyed.
    /// Factories return valid owned layers; callbacks contain all Rust panics.
    /// Callback outputs must initialize logical elements and preserve allocator lifetimes.
    pub unsafe fn register_custom_layer(
        &mut self,
        name: &str,
        creator: sys::ncnn_layer_creator_t,
        destroyer: sys::ncnn_layer_destroyer_t,
        userdata: *mut std::ffi::c_void,
    ) -> Result<()> {
        if self.loaded || creator.is_none() || destroyer.is_none() {
            return Err(Error::invalid(
                "Register complete factories before loading parameters",
            ));
        }
        let name = CString::new(name)?;
        self.guard.low_copy.set(false);
        status(sys::ncnn_rs_register_layer(
            self.raw,
            name.as_ptr(),
            0,
            creator,
            destroyer,
            userdata,
        ))?;
        self.custom_names.push(name);
        Ok(())
    }
    /// Exposes advanced network access and permanently disables low-copy outputs
    /// from this network, including its existing extractors.
    ///
    /// # Safety
    /// The caller upholds native lifetime, allocator and synchronization rules and
    /// must not use the handle after this network is dropped or cleared.
    pub unsafe fn as_raw(&self) -> sys::ncnn_net_t {
        self.guard.low_copy.set(false);
        self.raw
    }
}
impl Drop for Net {
    fn drop(&mut self) {
        unsafe {
            sys::ncnn_net_destroy(self.raw);
        }
    }
}
