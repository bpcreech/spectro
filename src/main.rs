use std::collections::VecDeque;
use std::io;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::SampleFormat;
use crossterm::{
    event::{self, Event, KeyCode, KeyEventKind},
    execute,
    terminal::{self, EnterAlternateScreen, LeaveAlternateScreen},
};
use ratatui::backend::CrosstermBackend;
use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::Color;
use ratatui::widgets::Widget;
use ratatui::Terminal;
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

// --- Constants ---

const FFT_SIZE: usize = 2048;
const HOP_SIZE: usize = 1024;
const MIN_FREQ: f32 = 20.0;
const MAX_FREQ: f32 = 8000.0;
const DB_MIN: f32 = -80.0;
const DB_MAX: f32 = 0.0;
const TARGET_FPS: u64 = 30;

// --- Audio Buffer ---

struct AudioBuffer {
    samples: VecDeque<f32>,
    sample_rate: u32,
}

// --- Audio Setup ---

fn setup_audio(buffer: Arc<Mutex<AudioBuffer>>) -> Result<cpal::Stream> {
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .ok_or_else(|| anyhow!("No input device found"))?;

    let supported_config = device.default_input_config()?;
    let sample_format = supported_config.sample_format();
    let config: cpal::StreamConfig = supported_config.into();

    let actual_sample_rate = config.sample_rate.0;
    let channels = config.channels as usize;

    // Store sample rate in the buffer
    {
        let mut buf = buffer.lock().unwrap();
        buf.sample_rate = actual_sample_rate;
    }

    let err_fn = |err: cpal::StreamError| {
        eprintln!("Audio stream error: {}", err);
    };

    let stream = match sample_format {
        SampleFormat::F32 => {
            let buffer = Arc::clone(&buffer);
            device.build_input_stream(
                &config,
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    let mut buf = buffer.lock().unwrap();
                    for frame in data.chunks(channels) {
                        let mono: f32 = frame.iter().sum::<f32>() / channels as f32;
                        buf.samples.push_back(mono);
                    }
                    // Keep buffer bounded (~2 seconds)
                    let max_samples = actual_sample_rate as usize * 2;
                    while buf.samples.len() > max_samples {
                        buf.samples.pop_front();
                    }
                },
                err_fn,
                None,
            )?
        }
        SampleFormat::I16 => {
            let buffer = Arc::clone(&buffer);
            device.build_input_stream(
                &config,
                move |data: &[i16], _: &cpal::InputCallbackInfo| {
                    let mut buf = buffer.lock().unwrap();
                    for frame in data.chunks(channels) {
                        let mono: f32 = frame
                            .iter()
                            .map(|&s| s as f32 / i16::MAX as f32)
                            .sum::<f32>()
                            / channels as f32;
                        buf.samples.push_back(mono);
                    }
                    let max_samples = actual_sample_rate as usize * 2;
                    while buf.samples.len() > max_samples {
                        buf.samples.pop_front();
                    }
                },
                err_fn,
                None,
            )?
        }
        SampleFormat::U16 => {
            let buffer = Arc::clone(&buffer);
            device.build_input_stream(
                &config,
                move |data: &[u16], _: &cpal::InputCallbackInfo| {
                    let mut buf = buffer.lock().unwrap();
                    for frame in data.chunks(channels) {
                        let mono: f32 = frame
                            .iter()
                            .map(|&s| (s as f32 / u16::MAX as f32) * 2.0 - 1.0)
                            .sum::<f32>()
                            / channels as f32;
                        buf.samples.push_back(mono);
                    }
                    let max_samples = actual_sample_rate as usize * 2;
                    while buf.samples.len() > max_samples {
                        buf.samples.pop_front();
                    }
                },
                err_fn,
                None,
            )?
        }
        format => {
            return Err(anyhow!("Unsupported sample format: {:?}", format));
        }
    };

    stream.play()?;
    Ok(stream)
}

// --- FFT Processor ---

struct FftProcessor {
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    scratch: Vec<Complex<f32>>,
}

impl FftProcessor {
    fn new(fft_size: usize) -> Self {
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(fft_size);
        let scratch_len = fft.get_inplace_scratch_len();

        // Precompute Hann window
        let window: Vec<f32> = (0..fft_size)
            .map(|i| {
                0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / (fft_size - 1) as f32).cos())
            })
            .collect();

        Self {
            fft,
            window,
            scratch: vec![Complex::new(0.0, 0.0); scratch_len],
        }
    }

    fn process(&mut self, samples: &[f32]) -> Vec<f32> {
        let n = samples.len();
        let half = n / 2;

        // Apply Hann window and convert to complex
        let mut buffer: Vec<Complex<f32>> = samples
            .iter()
            .zip(self.window.iter())
            .map(|(&s, &w)| Complex::new(s * w, 0.0))
            .collect();

        // Execute FFT in-place
        self.fft
            .process_with_scratch(&mut buffer, &mut self.scratch);

        // Compute magnitude spectrum (first half only — Nyquist symmetry)
        buffer[..half]
            .iter()
            .map(|c| {
                let magnitude = c.norm();
                // Convert to dB, normalize to 0.0..1.0
                let db = 20.0 * (magnitude / half as f32 + 1e-10).log10();
                ((db - DB_MIN) / (DB_MAX - DB_MIN)).clamp(0.0, 1.0)
            })
            .collect()
    }
}

// --- Frequency bin mapping (logarithmic) ---

fn compute_bin_indices(fft_size: usize, sample_rate: u32, display_rows: usize) -> Vec<usize> {
    let freq_per_bin = sample_rate as f32 / fft_size as f32;
    let max_bin = (fft_size / 2).saturating_sub(1);

    let log_min = MIN_FREQ.ln();
    let log_max = MAX_FREQ.ln();

    (0..display_rows)
        .map(|row| {
            let t = row as f32 / (display_rows.max(2) - 1) as f32;
            let freq = (log_min + t * (log_max - log_min)).exp();
            let bin = (freq / freq_per_bin).round() as usize;
            bin.min(max_bin)
        })
        .collect()
}

// --- Color mapping (magma-inspired palette) ---

fn magnitude_to_color(value: f32) -> Color {
    let stops: &[(f32, (u8, u8, u8))] = &[
        (0.0, (0, 0, 4)),
        (0.15, (20, 0, 60)),
        (0.3, (80, 0, 110)),
        (0.45, (150, 0, 120)),
        (0.6, (220, 50, 20)),
        (0.75, (250, 160, 30)),
        (0.9, (255, 230, 80)),
        (1.0, (255, 255, 255)),
    ];

    let v = value.clamp(0.0, 1.0);

    let mut lower = stops[0];
    let mut upper = stops[stops.len() - 1];
    for window in stops.windows(2) {
        if v >= window[0].0 && v <= window[1].0 {
            lower = window[0];
            upper = window[1];
            break;
        }
    }

    let range = upper.0 - lower.0;
    let t = if range > 0.0 {
        (v - lower.0) / range
    } else {
        0.0
    };

    let r = (lower.1 .0 as f32 + t * (upper.1 .0 as f32 - lower.1 .0 as f32)) as u8;
    let g = (lower.1 .1 as f32 + t * (upper.1 .1 as f32 - lower.1 .1 as f32)) as u8;
    let b = (lower.1 .2 as f32 + t * (upper.1 .2 as f32 - lower.1 .2 as f32)) as u8;

    Color::Rgb(r, g, b)
}

// --- Spectrograph data structure ---

struct Spectrograph {
    data: VecDeque<Vec<f32>>,
    max_columns: usize,
}

impl Spectrograph {
    fn new(max_columns: usize) -> Self {
        Self {
            data: VecDeque::with_capacity(max_columns),
            max_columns,
        }
    }

    fn push_column(&mut self, magnitudes: Vec<f32>) {
        if self.data.len() >= self.max_columns {
            self.data.pop_front();
        }
        self.data.push_back(magnitudes);
    }
}

impl Widget for &Spectrograph {
    fn render(self, area: Rect, buf: &mut Buffer) {
        let width = area.width as usize;
        let height = area.height as usize;
        if width == 0 || height == 0 {
            return;
        }
        let pixel_rows = height * 2; // Half-block doubles vertical resolution

        let data_len = self.data.len();
        let start_col = data_len.saturating_sub(width);

        for x in 0..width.min(data_len) {
            let col_idx = start_col + x;
            let column = &self.data[col_idx];

            for y in 0..height {
                // Two pixel rows per terminal row (half-block technique)
                // Terminal row 0 = top = highest frequency
                let top_pixel = pixel_rows - 1 - y * 2;
                let bot_pixel = top_pixel.saturating_sub(1);

                let top_val = if top_pixel < column.len() {
                    column[top_pixel]
                } else {
                    0.0
                };
                let bot_val = if bot_pixel < column.len() {
                    column[bot_pixel]
                } else {
                    0.0
                };

                let fg = magnitude_to_color(top_val);
                let bg = magnitude_to_color(bot_val);

                let cell = &mut buf[(area.x + x as u16, area.y + y as u16)];
                cell.set_char('\u{2580}'); // Upper half block '▀'
                cell.set_fg(fg);
                cell.set_bg(bg);
            }
        }
    }
}

// --- Main ---

fn main() -> Result<()> {
    // Install panic hook to restore terminal on panic
    let original_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |panic_info| {
        let _ = terminal::disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen);
        original_hook(panic_info);
    }));

    // Create shared audio buffer
    let audio_buffer = Arc::new(Mutex::new(AudioBuffer {
        samples: VecDeque::new(),
        sample_rate: 44100,
    }));

    // Start audio capture
    let _stream = setup_audio(Arc::clone(&audio_buffer))?;

    // Get actual sample rate
    let sample_rate = {
        let buf = audio_buffer.lock().unwrap();
        buf.sample_rate
    };

    // Initialize FFT processor
    let mut fft_processor = FftProcessor::new(FFT_SIZE);

    // Setup terminal
    terminal::enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;
    terminal.clear()?;

    // Get terminal dimensions and initialize spectrograph
    let size = terminal.size()?;
    let mut display_width = size.width as usize;
    let mut display_rows = size.height as usize * 2;
    let mut spectrograph = Spectrograph::new(display_width);
    let mut bin_indices = compute_bin_indices(FFT_SIZE, sample_rate, display_rows);

    // Main loop
    let frame_duration = Duration::from_millis(1000 / TARGET_FPS);
    let mut sample_buf: Vec<f32> = Vec::with_capacity(FFT_SIZE);

    loop {
        let frame_start = Instant::now();

        // Handle input events (non-blocking)
        if event::poll(Duration::from_millis(0))? {
            if let Event::Key(key) = event::read()? {
                if key.kind == KeyEventKind::Press {
                    match key.code {
                        KeyCode::Char('q') | KeyCode::Esc => break,
                        _ => {}
                    }
                }
            }
        }

        // Read and process audio samples
        {
            let mut buf = audio_buffer.lock().unwrap();
            while buf.samples.len() >= FFT_SIZE {
                sample_buf.clear();
                sample_buf.extend(buf.samples.iter().take(FFT_SIZE));

                // Advance by HOP_SIZE (overlapping windows)
                for _ in 0..HOP_SIZE {
                    buf.samples.pop_front();
                }

                // Process FFT
                let magnitudes = fft_processor.process(&sample_buf);

                // Map FFT bins to display rows using log-frequency mapping
                let column: Vec<f32> = bin_indices
                    .iter()
                    .map(|&bin| magnitudes.get(bin).copied().unwrap_or(0.0))
                    .collect();

                spectrograph.push_column(column);
            }
        }

        // Handle terminal resize
        let new_size = terminal.size()?;
        let new_width = new_size.width as usize;
        let new_rows = new_size.height as usize * 2;
        if new_width != display_width || new_rows != display_rows {
            display_width = new_width;
            display_rows = new_rows;
            spectrograph = Spectrograph::new(display_width);
            bin_indices = compute_bin_indices(FFT_SIZE, sample_rate, display_rows);
        }

        // Render
        terminal.draw(|frame| {
            frame.render_widget(&spectrograph, frame.area());
        })?;

        // Frame rate limiting
        let elapsed = frame_start.elapsed();
        if elapsed < frame_duration {
            std::thread::sleep(frame_duration - elapsed);
        }
    }

    // Cleanup
    terminal::disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    Ok(())
}
