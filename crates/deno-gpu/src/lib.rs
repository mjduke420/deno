//! The graphics card, shared by everything that computes on it.
//!
//! Other programs can fill the card's memory at any moment. That has to come back as an error
//! the caller can recover from, so all work goes through [`Gpu::checked`].

use std::sync::mpsc;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("no usable graphics card: {0}")]
    NoCard(String),
    #[error("the graphics card is out of memory")]
    OutOfMemory,
    #[error("graphics card: {0}")]
    Failed(String),
}

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub name: String,
}

/// One entry point of a shader.
pub struct Kernel {
    pipeline: wgpu::ComputePipeline,
    label: &'static str,
}

/// One run of a kernel over a grid of pixels.
pub struct Pass<'a> {
    pub kernel: &'a Kernel,
    /// Only the bindings this kernel uses.
    pub buffers: Vec<(u32, wgpu::Buffer)>,
    pub width: u32,
    pub height: u32,
}

/// Side of the square of pixels each kernel handles at once: `@workgroup_size(8, 8)`.
const GROUP: u32 = 8;

impl Gpu {
    pub fn new() -> Result<Self, Error> {
        let no_card = |error: &dyn std::fmt::Display| Error::NoCard(error.to_string());
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|error| no_card(&error))?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("deno"),
            // A 24 megapixel photo needs far larger buffers than the default limits allow.
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .map_err(|error| no_card(&error))?;
        Ok(Self {
            device,
            queue,
            name: adapter.get_info().name,
        })
    }

    /// A card that the window has already opened. It needs the card's full limits: see `new`.
    pub fn shared(device: wgpu::Device, queue: wgpu::Queue, name: String) -> Self {
        Self {
            device,
            queue,
            name,
        }
    }

    /// Do some work on the card, with anything that goes wrong returned as an error.
    pub fn checked<T>(&self, work: impl FnOnce() -> T) -> Result<T, Error> {
        let invalid = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let memory = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let result = work();
        // Innermost first.
        let memory = pollster::block_on(memory.pop());
        let invalid = pollster::block_on(invalid.pop());
        if memory.is_some() {
            return Err(Error::OutOfMemory);
        }
        match invalid {
            Some(error) => Err(Error::Failed(error.to_string())),
            None => Ok(result),
        }
    }

    pub fn kernels<const N: usize>(
        &self,
        source: &str,
        entries: [&'static str; N],
    ) -> Result<[Kernel; N], Error> {
        self.checked(|| {
            let module = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: None,
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                });
            entries.map(|label| Kernel {
                label,
                pipeline: self
                    .device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(label),
                        layout: None,
                        module: &module,
                        entry_point: Some(label),
                        compilation_options: Default::default(),
                        cache: None,
                    }),
            })
        })
    }

    /// Room for `count` numbers. What is in it to begin with is zeros.
    pub fn numbers(&self, label: &str, count: usize) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (count * size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn upload(&self, label: &str, values: &[f32]) -> wgpu::Buffer {
        self.filled(
            label,
            bytemuck::cast_slice(values),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )
    }

    pub fn uniform(&self, label: &str, value: &impl bytemuck::NoUninit) -> wgpu::Buffer {
        self.filled(
            label,
            bytemuck::bytes_of(value),
            wgpu::BufferUsages::UNIFORM,
        )
    }

    // Not `create_buffer_init`, which panics when the card is full.
    fn filled(&self, label: &str, contents: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: contents.len() as u64,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buffer, 0, contents);
        buffer
    }

    /// Run passes one after the other, each seeing what the ones before it wrote.
    pub fn run(&self, passes: &[Pass]) {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        for pass in passes {
            let entries: Vec<_> = pass
                .buffers
                .iter()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(pass.kernel.label),
                layout: &pass.kernel.pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            let mut compute = encoder.begin_compute_pass(&Default::default());
            compute.set_pipeline(&pass.kernel.pipeline);
            compute.set_bind_group(0, &group, &[]);
            compute.dispatch_workgroups(pass.width.div_ceil(GROUP), pass.height.div_ceil(GROUP), 1);
        }
        self.queue.submit([encoder.finish()]);
    }

    /// Wait until the card has done everything it was given.
    pub fn finish(&self) -> Result<(), Error> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map(|_| ())
            .map_err(|error| Error::Failed(error.to_string()))
    }

    /// Copy a buffer's numbers back from the card.
    pub fn read(&self, buffer: &wgpu::Buffer) -> Result<Vec<f32>, Error> {
        let reading = self.read_later(buffer)?;
        self.finish()?;
        reading.numbers()
    }

    /// Start copying a buffer's numbers back, without waiting for them.
    pub fn read_later(&self, buffer: &wgpu::Buffer) -> Result<Reading, Error> {
        let copy = self.checked(|| {
            let copy = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("read back"),
                size: buffer.size(),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = self.device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(buffer, 0, &copy, 0, buffer.size());
            self.queue.submit([encoder.finish()]);
            copy
        })?;
        let (sender, ready) = mpsc::channel();
        copy.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = sender.send(result);
        });
        Ok(Reading { copy, ready })
    }
}

/// Numbers on their way back from the card.
pub struct Reading {
    copy: wgpu::Buffer,
    ready: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

impl Reading {
    /// The numbers, or None if they are not here yet.
    pub fn try_numbers<T: bytemuck::Pod>(&self, gpu: &Gpu) -> Option<Result<Vec<T>, Error>> {
        if let Err(error) = gpu.device.poll(wgpu::PollType::Poll) {
            return Some(Err(Error::Failed(error.to_string())));
        }
        match self.ready.try_recv() {
            Ok(result) => Some(self.copied(result)),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(error) => Some(Err(Error::Failed(error.to_string()))),
        }
    }

    fn numbers(&self) -> Result<Vec<f32>, Error> {
        let result = self.ready.recv();
        self.copied(result.map_err(|error| Error::Failed(error.to_string()))?)
    }

    fn copied<T: bytemuck::Pod>(
        &self,
        result: Result<(), wgpu::BufferAsyncError>,
    ) -> Result<Vec<T>, Error> {
        let failed = |error: &dyn std::fmt::Display| Error::Failed(error.to_string());
        result.map_err(|error| failed(&error))?;
        let bytes = self
            .copy
            .get_mapped_range(..)
            .map_err(|error| failed(&error))?;
        Ok(bytemuck::pod_collect_to_vec(&bytes))
    }
}
