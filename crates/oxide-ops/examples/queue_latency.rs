//! Breaks down the cost of one synchronous kernel submission.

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

    for _ in 0..20 {
        let command = queue.command_buffer()?;
        command.commit();
        command.wait_until_completed();
    }
    let start = Instant::now();
    for _ in 0..rounds {
        let command = queue.command_buffer()?;
        command.commit();
        command.wait_until_completed();
    }
    let bare = start.elapsed().as_secs_f64() * 1e6 / f64::from(rounds);

    for _ in 0..20 {
        let command = queue.command_buffer()?;
        {
            let _encoder = command.compute()?;
        }
        command.commit();
        command.wait_until_completed();
    }
    let start = Instant::now();
    for _ in 0..rounds {
        let command = queue.command_buffer()?;
        {
            let _encoder = command.compute()?;
        }
        command.commit();
        command.wait_until_completed();
    }
    let encoder = start.elapsed().as_secs_f64() * 1e6 / f64::from(rounds);

    for _ in 0..20 {
        let command = queue.command_buffer()?;
        {
            let encoder = command.compute()?;
            encoder.set_pipeline(&pipeline);
            encoder.set_buffer(&target, 0, 0)?;
            encoder.dispatch([1, 1, 1], [32, 1, 1]);
        }
        command.commit();
        command.wait_until_completed();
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
        command.wait_until_completed();
    }
    let one = start.elapsed().as_secs_f64() * 1e6 / f64::from(rounds);

    for _ in 0..20 {
        let command = queue.command_buffer()?;
        {
            let encoder = command.compute()?;
            encoder.set_pipeline(&pipeline);
            encoder.set_buffer(&target, 0, 0)?;
            for _ in 0..4 {
                encoder.dispatch([1, 1, 1], [32, 1, 1]);
            }
        }
        command.commit();
        command.wait_until_completed();
    }
    let start = Instant::now();
    for _ in 0..rounds {
        let command = queue.command_buffer()?;
        {
            let encoder = command.compute()?;
            encoder.set_pipeline(&pipeline);
            encoder.set_buffer(&target, 0, 0)?;
            for _ in 0..4 {
                encoder.dispatch([1, 1, 1], [32, 1, 1]);
            }
        }
        command.commit();
        command.wait_until_completed();
    }
    let four = start.elapsed().as_secs_f64() * 1e6 / f64::from(rounds);

    println!(
        "bare {bare:.1} us, encoder {encoder:.1} us, one dispatch {one:.1} us, four dispatches {four:.1} us"
    );
    Ok(())
}
