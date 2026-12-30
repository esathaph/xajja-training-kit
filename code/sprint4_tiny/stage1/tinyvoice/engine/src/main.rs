//! tinyvoice-engine VOICE.bin OUT_DIR [--dry] [--speed S] [--first N] [--piece N] [--repeat N] [--control A,B,..] [--seed N] [--finish A,B,..]
//! One sentence per line on stdin, as numbers: phoneme tone place phoneme tone place ... Writes OUT_DIR/0.f32, 1.f32 ... (24 kHz, 32-bit floats; "-" writes
//! nothing; with --finish left and right in turn, see finish.rs) and prints one JSON line for each: seconds of sound, ms to the first piece and to the first audible sample's piece, ms in all (best of N).
use std::{fs, io, io::BufRead, time::Instant};
use tinyvoice::{finish::Finish, Voice, RATE};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let option = |k: &str| a.iter().position(|x| x == k).map(|i| a.get(i + 1).and_then(|x| x.parse::<f32>().ok()).unwrap_or(0.0));
    let t = Instant::now();
    let bytes = fs::read(&a[0]).expect("voice file");
    let mut v = Voice::open(&bytes).expect("damaged voice file");
    eprintln!("{{\"open_ms\": {:.1}}}", t.elapsed().as_secs_f64() * 1e3);
    v.dry = option("--dry").is_some();
    if let Some(n) = option("--first") { v.first = n as usize }
    if let Some(n) = option("--piece") { v.piece = n as usize }
    if let Some(i) = a.iter().position(|x| x == "--control") { v.control = a[i + 1].split(',').map(|x| x.parse().expect("a number")).collect() }
    if let Some(n) = option("--seed") { v.seed = n as u32 }
    let settings: Option<Vec<f64>> = a.iter().position(|x| x == "--finish").map(|i| a[i + 1].split(',').map(|x| x.parse().expect("a number")).collect());
    for (k, line) in io::stdin().lock().lines().enumerate() {
        let ids: Vec<u8> = line.unwrap().split_whitespace().map(|x| x.parse().expect("a number from 0 to 255")).collect();
        let take = |k: usize| ids.iter().skip(k).step_by(3).copied().collect::<Vec<_>>();
        let (p, t, s) = (take(0), take(1), take(2));
        let (mut best, mut out, mut pieces) = ([f64::MAX; 3], vec![], 0);
        for _ in 0..option("--repeat").unwrap_or(1.0) as usize {
            let clock = Instant::now();
            let ms = || clock.elapsed().as_secs_f64() * 1e3;
            if let Err(e) = v.start(&p, &t, &s, option("--speed").unwrap_or(1.0)) { println!("{{\"refused\": \"{e}\"}}"); break }
            best[0] = best[0].min(ms());
            (out, pieces) = (vec![], 0);
            let mut finish = settings.as_ref().map(|s| Finish::new(s).expect("settings of the finish"));
            while let Some(x) = v.next() {
                let x = finish.as_mut().map_or_else(|| x.clone(), |f| f.run(&x, false));
                if pieces == 0 { best[1] = best[1].min(ms()) }
                out.extend(x);
                pieces += 1;
            }
            if let Some(f) = &mut finish { out.extend(f.run(&[], true)) }
            best[2] = best[2].min(ms());
        }
        let ears = if settings.is_some() { 2 } else { 1 };
        let quiet = out.iter().position(|x| x.abs() > 0.01).unwrap_or(0);
        println!("{{\"seconds\": {:.3}, \"start_ms\": {:.2}, \"first_ms\": {:.2}, \"all_ms\": {:.2}, \"pieces\": {pieces}, \"quiet_ms\": {:.0}}}", (out.len() / ears) as f64 / RATE as f64, best[0], best[1], best[2], (quiet / ears) as f64 / 24.0);
        if a[1] != "-" { fs::write(format!("{}/{k}.f32", a[1]), out.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap() }
    }
}
