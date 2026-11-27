# NeuralRysum

Causal, real-time audio-to-organ resynthesis. Any input (a voice, a guitar, a
full mix) or MIDI plays the sound of one specific pipe organ, the "Rysum"
instrument the model was trained on, including its tuning and its room.

Version 2 replaces v1's split-rate autoencoder. v1 leaked the input's timbre
into the output: a voice came out as a noisier voice. v2 closes that path by
construction. The only link from the input waveform to the output is a small
set of **voices**, each a fractional MIDI key, a gate and two timers:

```
audio --> PitchEstimator --> VoiceTracker --> voices (key, gate, ages) --> OrganSynth --> organ
MIDI  -----------------------------------------------^                        ^
audio --> slow timbre encoder (z + 3 descriptors, Follow only) ---------------/
knobs  (z + 3 descriptors, Manual) -------------------------------------------/
```

- **Pitch estimator.** A causal 2-D CNN (17 k parameters) over a multi-window
  log-frequency spectrum with harmonic stacking. It is trained only on synthetic
  sounds with random timbre, so it reports pitch and nothing else.
- **Voice tracker.** Plain code, not learned. It turns salience peaks into up to
  8 voices and folds them into the organ's range, C2 up to (not including) C6.
- **Organ synth.** For each voice, a network predicts 511 harmonic amplitudes on
  key/2 (which covers every rank from 16′ upwards) and 32 noise-band gains.
  Wavetables play the harmonics, and a learned 2 s room impulse response follows.
  The synth never sees the input waveform.
- **Timbre.** An 8-dim latent `z` plus brightness, noisiness and spread. In
  Manual mode these are fixed knob values. In Follow mode, v1's slow encoder
  reads them from the input at 23 Hz, one 42.7 ms frame late.

Full description, measurements and integration guide:
[docs/NeuralRysum_v2_paper.md](docs/NeuralRysum_v2_paper.md). The v1 design is in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Results (final models: estimator 40 k steps, synth 150 k steps)

| | v1 | v2 |
|---|---|---|
| Level above 5 kHz vs. input (leak test, Manual) | −17.5 dB | **−36.5 dB** |
| Output for silent input | −55 dBFS, 750 Hz tone | **digital silence** |
| Notes on the right pitch (Manual) | 98 % | 94 % |
| Audio-path note detection | – | 9–33 ms (faster for higher notes) |
| MIDI-path latency | – | 2.7–5.3 ms |
| Parameters | – | 0.85 M |

Known limits: the lowest octave detects slowly and can make octave errors.
Repeated notes on the same key merge into one note. Dense mixes are cut down to
their 8 most salient pitches. The organ has no dynamics, so neither does the
synth. See Section 7 of the report.

**Where it runs.** The C++ port of v2 lives in the Rysum plugin, where it is the
stop *Vox humana 8′*. That port has an AVX2 estimator, eight Ambisonics pipe
sources, per-voice velocity and aftertouch, and takes about 15 % of one core with
everything on (report, Section 8.5). This repository holds the PyTorch models,
training, evaluation and the `.nrv2` export for that port. `engine/` and
`plugin/` here are still the **v1** engine and JUCE plugin, which load `.nrys`
files.

## 1. Install

```
pip install torch            # for a GPU build see pytorch.org
pip install -e .[dev]
pytest                       # tests/test_v2.py covers v2; the engine tests need g++ or clang++
```

## 2. Prepare the organ data

The source is a folder of Rysum renders (10 s clips, each with its MIDI note
list). v2 uses the `pipe` and `registration` clips and measures every note's
real pitch from the audio, so the synth learns the organ's unequal temperament.

```
python -m neuralrysum.organ_data <rysum_renders> data/rysum_organ_v2 --kinds pipe,registration
```

## 3. Train

The two models are trained separately and meet only at the voice interface.

```
# pitch estimator: synthetic data generated on the GPU, no dataset needed (~3.4 h on an RTX 5070)
python -m neuralrysum.train_pitch --out runs/pitch --steps 40000 --channels 24

# organ synth: trained on ground-truth voices from the MIDI note lists
python -m neuralrysum.train_synth --data data/rysum_organ_v2 --out runs/synth --warmup_adv 40000
```

The synth trains for 150 k steps by default. It uses a spectral loss only until
`--warmup_adv`; after that, a multi-resolution STFT discriminator joins.

## 4. Render and evaluate

```
python -m neuralrysum.v2 --pitch runs/pitch/last.pt --synth runs/synth/last.pt --in in.wav --out out.wav [--follow]
python scripts/leak_test.py --data data/rysum_organ_v2 --ckpt runs/synth/last.pt --pitch runs/pitch/last.pt --detail
python scripts/render_compare.py input.wav out_dir --pitch runs/pitch/last.pt --synth runs/synth/last.pt
```

The leak test sends a sawtooth, sung vowels and a plucked string through the
model in Manual and in Follow mode. It reports how much of the input's spectrum
and top end survives.

## 5. Export for the C++ engine

```
python -m neuralrysum.export_v2 --pitch runs/pitch/last.pt --synth runs/synth/last.pt --data data/rysum_organ_v2 --out vox.nrv2
python scripts/make_v2_reference.py --pitch runs/pitch/last.pt --synth runs/synth/last.pt --model vox.nrv2 --out vox_ref.bin
```

The `.nrv2` file (about 3.4 MB) contains all weights, the config, the harmonic
phases, the log-bin tables, the Manual timbre and the PCA axes of `z`. The
reference vectors let a port check itself against `V2.transfer` (audio) and
`V2.midi` (MIDI).

## Layout

```
neuralrysum/
  pitch.py, pitch_data.py, train_pitch.py    v2 pitch estimator and its synthetic data
  synth.py, organ_data.py, train_synth.py    v2 organ synth and its dataset
  v2.py, export_v2.py                        v2 end-to-end model, tracker and .nrv2 export
  model.py, train.py, export.py, infer.py    v1 split-rate model (its encoder is v2's timbre path)
scripts/       leak test, comparison renders, reference vectors, data helpers
engine/        v1 real-time C++ engine (header-only)
plugin/        v1 JUCE plugin (VST3 + standalone)
tests/         v2 tests, v1 causality / parity / latency tests
docs/          v2 technical report, v1 architecture
```

## v1 (legacy)

v1 is a split-rate autoencoder with a fast path every 64 samples and a slow
timbre latent. It supports audio, MIDI and free generation, and comes with its
own engine and plugin in this repository. It is kept for reference and because
v2 reuses its timbre encoder. Train with `python -m neuralrysum.train`, export
with `python -m neuralrysum.export`, then build `plugin/` with CMake and Visual
Studio 2022. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for details.
