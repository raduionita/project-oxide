//! Measures submission latency when command buffers are pipelined instead of awaited.

use std::time::Instant;

use oxide_metal::Device;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = Device::system_default()?;
    let queue = device.cached_queue()?;
    let metallib = oxide_kernels::METALLIB.ok_or("no metallib")?;
    let library = device.cached_library(metallib)?;
    let pipeline = device.cached_pipeline(&library, "touch_u32")?;
    let target = device.allocate(4096)?;
    let rounds = 200;

    let submit = |count: usize| -> Result<std::time::Duration, Box<dyn std::error::Error>> {
        let mut live = Vec::with_capacity(count);
        let start = Instant::now();
        for _ in 0..count {
            let command = queue.command_buffer()?;
            {
                let encoder = command.compute()?;
                encoder.set_pipeline(&pipeline);
                encoder.set_buffer(&target, 0, 0)?;
                encoder.dispatch([1, 1, 1], [32, 1, 1]);
            }
            command.commit();
            live.push(command);
        }
        for command in &live {
            command.wait_until_completed();
            command.check()?;
        }
        Ok(start.elapsed())
    };

    for _ in 0..20 {
        submit(10)?;
    }
    let elapsed = submit(rounds)?;
    println!(
        "all committed then awaited: {:.1} us per submission",
        elapsed.as_secs_f64() * 1e6 / rounds as f64
    );

    let depth = 4;
    let mut live = Vec::with_capacity(depth);
    for _ in 0..20 {
        for _ in 0..10 {
            let command = queue.command_buffer()?;
            {
                let encoder = command.compute()?;
                encoder.set_pipeline(&pipeline);
                encoder.set_buffer(&target, 0, 0)?;
                encoder.dispatch([1, 1, 1], [32, 1, 1]);
            }
            command.commit();
            live.push(command);
            if live.len() == depth {
                for command in live.drain(..) {
                    command.wait_until_completed();
                }
            }
        }
    }
    let start = Instant::now();
    for _ in 0..rounds {
        let command = queue.command_buffer()?;
        {
            let encoder = command.compute()?;
            encoder.set_pipeline(&pipeline);
            encoder.set_buffer(&target, 0, 0)?;
            encoder.dispatch([1, 1, 1], [32, 1, 1]);
        }
        command.commit();
        live.push(command);
        if live.len() == depth {
            for command in live.drain(..) {
                command.wait_until_completed();
            }
        }
    }
    for command in live.drain(..) {
        command.wait_until_completed();
    }
    println!(
        "pipelined depth {depth}: {:.1} us per submission",
        start.elapsed().as_secs_f64() * 1e6 / rounds as f64
    );
    Ok(())
}
