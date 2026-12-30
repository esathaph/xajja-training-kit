//! Needs a voice file: TINYVOICE_BIN=.../voice_xxs.bin cargo test --release
use tinyvoice::{finish::Finish, Voice};
fn bytes() -> Vec<u8> { std::fs::read(std::env::var("TINYVOICE_BIN").expect("set TINYVOICE_BIN to a voice file")).unwrap() }
struct Dice(u32);
impl Dice {
    fn roll(&mut self, n: usize) -> usize { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 17; self.0 ^= self.0 << 5; self.0 as usize % n }
    fn ids(&mut self, n: usize) -> [Vec<u8>; 3] { [54, 6, 4].map(|k| (0..n).map(|_| self.roll(k) as u8).collect()) }
}
fn all(v: &mut Voice) -> Vec<f32> { let mut y = vec![]; while let Some(x) = v.next() { assert!(!x.is_empty()); y.extend(x) } assert!(v.next().is_none()); y }

#[test] fn damaged_files_are_refused() {
    let b = bytes();
    assert!(Voice::open(&b).is_some() && Voice::open(&[]).is_none() && Voice::open(&b[..b.len() - 1]).is_none() && Voice::open(&b[..159]).is_none());
    for i in [0, 4, 9, 12, 40, 131, 160, b.len() - 1] { let mut c = b.clone(); c[i] ^= 4; assert!(Voice::open(&c).is_none(), "byte {i}") }
}
#[test] fn wrong_input_is_refused_and_does_no_harm() {
    let mut v = Voice::open(&bytes()).unwrap();
    assert!(v.next().is_none());
    assert!(v.start(&[], &[], &[], 1.0).is_ok() && v.next().is_none());
    for (p, t, s, x) in [(&[1, 2][..], &[1][..], &[1, 1][..], 1.0), (&[54], &[1], &[1], 1.0), (&[1], &[6], &[1], 1.0), (&[1], &[1], &[4], 1.0), (&[1], &[1], &[1], 0.0), (&[1], &[1], &[1], f32::NAN), (&[1; 1025], &[1; 1025], &[1; 1025], 1.0)] {
        assert!(v.start(p, t, s, x).is_err() && v.next().is_none());
    }
}
#[test] fn pieces_and_restarts_change_nothing() {
    let (mut v, mut d) = (Voice::open(&bytes()).unwrap(), Dice(7));
    for n in [1, 2, 3, 5, 9, 20, 60] {
        let [p, t, s] = d.ids(n);
        for dry in [true, false] {
            v.dry = dry;
            (v.first, v.piece) = (1 << 20, 16);
            v.start(&p, &t, &s, 1.0).unwrap();
            let one = all(&mut v);
            assert!(one.iter().all(|x| x.is_finite()) && (dry && one.len() % 256 == 0 || !dry && (one.len() - 976) % 256 == 0));
            assert!(dry || one.iter().all(|x| x.abs() <= 0.8913));
            for (a, b) in [(1, 1), (2, 7), (8, 16)] {
                (v.first, v.piece) = (a, b);
                v.start(&t, &t, &s, 1.0).unwrap(); // left in the middle
                v.next();
                v.start(&p, &t, &s, 1.0).unwrap();
                assert!(all(&mut v) == one, "{n} symbols, pieces of {a} and {b}");
            }
        }
    }
}
#[test] fn speed_and_the_longest_text() {
    let (mut v, mut d) = (Voice::open(&bytes()).unwrap(), Dice(9));
    let [p, t, s] = d.ids(80);
    let len = |v: &mut Voice, x| { v.start(&p, &t, &s, x).unwrap(); all(v).len() as f64 };
    let (slow, one, fast) = (len(&mut v, 0.5), len(&mut v, 1.0), len(&mut v, 2.0));
    assert!((slow / one - 2.0).abs() < 0.1 && (fast / one - 0.5).abs() < 0.1, "{slow} {one} {fast}");
    let [p, t, s] = d.ids(1024);
    v.start(&p, &t, &s, 1.0).unwrap();
    assert!(all(&mut v).iter().all(|x| x.is_finite()));
}
#[test] fn dials_and_noise() {
    let (mut v, mut d) = (Voice::open(&bytes()).unwrap(), Dice(11));
    let ([p, t, s], n) = (d.ids(30), v.dials());
    v.control = vec![0.0; n + 1];
    assert!(v.start(&p, &t, &s, 1.0).is_err() && v.next().is_none());
    v.control = vec![0.0; n];
    v.start(&p, &t, &s, 1.0).unwrap();
    let one = all(&mut v);
    if n == 0 { return } // the voice of v0.1 has neither
    v.seed = 2;
    v.start(&p, &t, &s, 1.0).unwrap();
    let two = all(&mut v);
    assert!(two.len() == one.len() && two != one);
    for i in 0..n {
        v.control = vec![0.0; n];
        v.control[i] = 1.0;
        v.start(&p, &t, &s, 1.0).unwrap();
        assert!(all(&mut v).iter().all(|x| x.is_finite()), "dial {i}");
    }
    v.control[0] = f32::NAN;
    assert!(v.start(&p, &t, &s, 1.0).is_err());
}
#[test] fn the_finish_does_not_care_about_pieces() {
    let (mut v, mut d) = (Voice::open(&bytes()).unwrap(), Dice(13));
    let [p, t, s] = d.ids(60);
    v.start(&p, &t, &s, 1.0).unwrap();
    let x = all(&mut v);
    assert!(Finish::new(&[1.0, 1.0]).is_none() && Finish::new(&[1.0, f64::NAN, 1.0]).is_none() && Finish::new(&[1.0; 9]).is_none());
    let new = || Finish::new(&[2.0, 0.5, 0.05, 0.9, -1.8, 0.9, -1.79, 0.81]).unwrap();
    let mut f = new();
    let one = f.run(&x, true);
    assert_eq!(one.len(), 2 * (x.len() + 12000));
    for n in [1, 333, 4096] {
        let (mut f, mut y) = (new(), vec![]);
        for b in x.chunks(n) { y.extend(f.run(b, false)) }
        y.extend(f.run(&[], true));
        assert!(y == one, "pieces of {n}");
    }
    let loud = Finish::new(&[30.0, 3.0, 0.3]).unwrap().run(&x, true);
    assert!(loud.iter().all(|y| y.abs() <= 0.8913) && loud.iter().any(|y| y.abs() > 0.8) && one.iter().rev().take(200).all(|y| y.abs() < 1e-3));
}
