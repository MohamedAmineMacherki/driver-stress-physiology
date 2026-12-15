# Stress while driving: what skin, heart and breathing show in real traffic

One driver, one real drive through city streets and highways, with 15 minutes of rest before and after. The project extracts five physiological measures minute by minute, compares rest with driving, and checks how well a simple classifier separates the two when it is tested honestly.

![Skin conductance, heart rate and breathing over the whole drive](figures/drive_1_overview.png)

## Results

79 minutes, split into 75 one-minute windows (26 rest, 49 driving). Windows that straddle the start or end of the drive are skipped.

| Measure | Rest | Driving | Effect size (Cohen's d) |
| --- | --- | --- | --- |
| Heart rate (bpm) | 66.7 ± 2.1 | 70.3 ± 3.1 | +1.35 |
| Heart rate variability, RMSSD (ms) | 85.7 ± 10.0 | 69.8 ± 11.3 | −1.47 |
| Foot skin conductance level | 1.33 ± 0.49 | 2.18 ± 1.07 | +1.02 |
| Skin conductance responses per minute | 0.00 | 0.94 ± 1.33 | +0.99 |
| Breathing rate (breaths/min) | 16.9 ± 1.2 | 19.7 ± 2.7 | +1.32 |

Every measure moves in the expected direction: faster heart and breathing, lower heart rate variability, more sweating. Skin conductance reacts most visibly, with sharp responses at specific moments of the drive, but it also recovers slowly: it is still elevated 10 minutes into the final rest.

![Rest vs driving, minute by minute](figures/drive_2_rest_vs_driving.png)

**Classifier.** Logistic regression on the five measures, rest vs driving (balanced accuracy):

| Evaluation | Balanced accuracy |
| --- | --- |
| Random 5-fold over minutes (mean of 20 repeats) | 87.6% |
| Train on the first half of the record, test on the second half | 80.4% |

Random folds put neighbouring minutes in training and test, so they flatter the model. Tested on the later part of the record, skin conductance alone drops to chance (50%), because its slow recovery makes the final rest look like driving. Breathing rate (77.7%) and RMSSD (74.5%) carry over best.

![Balanced accuracy by feature and evaluation](figures/drive_3_classifier.png)

## Method

- Segments from the experimenter's marker presses in the record
- R peaks with NeuroKit2 on the 496 Hz ECG; intervals more than 30% from the minute's median removed
- Skin conductance low-passed at 1 Hz; responses are peaks with prominence ≥ 0.05
- Breathing rate from the spectral peak of the respiration signal (0.1–0.7 Hz) in each minute

## Run it

```bash
pip install -r requirements.txt
python driver_stress.py
```

The script downloads record `drive02` from PhysioNet with `wfdb`. To use a local copy, pass its folder: `python driver_stress.py path/to/folder`.

## Data

[Stress Recognition in Automobile Drivers](https://physionet.org/content/drivedb/1.0.0/), record drive02. Open Data Commons Attribution License v1.0. Please cite Healey JA, Picard RW, "Detecting stress during real-world driving tasks using physiological sensors", IEEE Transactions on Intelligent Transportation Systems 6(2):156-166 (2005), and Goldberger AL et al., Circulation 101(23):e215-e220 (2000).

## Limitations

One driver, one drive. "Driving" mixes city and highway, so it measures load in general, not stress in particular. Minutes are not independent, so the effect sizes overstate how separable the conditions are.

## Next steps

- [ ] Run all drivers in the database and test on drivers not seen in training
- [ ] Separate city and highway segments
- [ ] Use the decomposition of skin conductance into tonic and phasic parts (cvxEDA)

## Licence

Code under the MIT licence. See [LICENSE](LICENSE).
