### How it works

1. The image is converted to grey, resized to 800 × 128 and normalised.
2. Two U-Net models (EfficientNet-B3 and EfficientNet-B4 encoders) predict a probability for every pixel and each of the 4 defect types.
3. In **accurate** mode each model also sees 3 flipped copies (test-time augmentation), and all predictions are averaged.
4. Each defect type has its own probability threshold and minimum area, tuned on 1,140 validation images to keep false alarms low.
5. Defect area, regions and confidence are converted into a severity score and a **PASS / REWORK / REJECT** decision.

### Model performance (validation)

| | Score | Dice | F1 |
|---|---|---|---|
| Scratch U-Net | 0.547 | 0.463 | 0.523 |
| B3 | 0.736 | 0.641 | 0.845 |
| B4 | 0.737 | 0.642 | 0.842 |
| **Ensemble + TTA + tuned post-processing** | **0.742** | **0.642** | **0.872** |

Score = 0.7 × Dice (defective pairs) + 0.3 × empty accuracy (clean pairs).

### Known limitations

- Small defects (under 1,000 px) are harder (Dice 0.43 vs 0.82 for large ones).
- Type B is rare in training data (about 300 images) and has the lowest Dice.
- Defect types are anonymised, so the severity weights are example values. Change them in `steelsense/config.py`.

Built by **Preeti Maurya** · [Source code on GitHub](https://github.com/23f2003521/steelsense-ai) · REST API docs at [`/docs`](/docs)
