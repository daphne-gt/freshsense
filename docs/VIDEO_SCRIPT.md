# FreshSense - group video script (target 8–9 min, hard limit < 10 min)

Format: screen recording (blog scrolled on screen + code + live demo), each member records their own part
with voice (OBS / Zoom / QuickTime / Clipchamp), then concatenate. ~130 spoken words ≈ 1 minute.
Upload to YouTube as **Unlisted**, then run `python scripts/update_blog.py --video <URL>`.

| # | Speaker | Time | On screen |
|---|---------|------|-----------|
| 0 | Sygne | 0:00–0:20 | Blog title block, team names |
| 1 | Sygne | 0:20–2:20 | Section I, TOC, Section II, Fig. 1 |
| 2 | Clara | 2:20–4:30 | Section III-B, `src/vision/`, Table IV, Fig. 2–4 |
| 3 | Daphné | 4:30–6:40 | Section II-B equation, `src/tabular/`, Table V, Fig. 5–7 |
| 4 | Radu | 6:40–8:40 | Live demo of the web app, Section III-D, Fig. 8 |
| 5 | Sygne | 8:40–9:10 | Section VI, closing |

> Numbers in *italics-brackets* must be read from the final blog (they change after the real CNN run).

---

## Part 1 - Sygne: introduction, data, related work (~2 min)

"Hi, we are Clara, Daphné, Radu and Sygne, and this is **FreshSense**, our project for ITE351, AI and Applications.

Let's start with the *why*. According to UNEP's Food Waste Index Report 2024, about 1.05 billion tonnes of food were wasted in 2022, roughly one fifth of all food available to consumers, and around 60 percent of it in households. A lot of this waste comes from uncertainty: fresh produce has no date at all, and printed dates ignore how the food was actually stored. A banana on a warm counter and an apple in the fridge live on very different clocks.

So our question was: from one photo plus a few storage details, can AI tell you whether an item is still fresh, how many days it has left, and what you should eat first?

[scroll to Fig. 1] FreshSense chains three components. A CNN recognises the fruit and outputs the probability that it is fresh. That probability, together with temperature, humidity and packaging, goes into a regression model that predicts the remaining days. A recommender then sorts the inventory and suggests recipes.

[scroll to Section II] We use two datasets. For images, the public Kalluri dataset: about thirteen thousand six hundred photos of fresh and rotten apples, bananas and oranges, with a fixed train/test split. For shelf life, no public dataset links storage conditions to remaining days, so Daphné built a simulated dataset from the Q10 temperature model used in food science - we are transparent about that throughout the blog.

[scroll to Section V] In related work, papers such as Palakodati et al. and Amin et al. show that transfer learning works very well for fresh/rotten classification, and Mukhiddinov et al. use YOLOv4 detection. Our contribution is combining the visual score with condition-aware shelf-life prediction. Clara, over to you."

## Part 2 - Clara: CNN freshness classification (~2 min)

"Thanks Sygne. My part is recognising the food and its freshness.

[show Fig. 1] These are examples from the Kalluri dataset: fresh and rotten apples, bananas and oranges. Notice the black rotated borders and the little noise dots - they are already in the dataset, which tells us it contains augmented copies of the same photos. Keep that in mind for the results.

[show Section III-B / Table III] Training a deep network from scratch on eleven thousand images would overfit, so I used **transfer learning** from ImageNet with two lightweight backbones: **MobileNetV2**, 2.3 million parameters, and **EfficientNetB0**, 4.1 million. On top I added global average pooling, dropout 0.2 and a six-class softmax - fresh or rotten for each fruit - and the augmentation layers are inside the model. I trained the new head for 10 epochs with the backbone frozen, then unfroze the last 30 layers and fine-tuned for 5 epochs at a learning rate of 10 to the minus 5.

[Fig. 3] Validation accuracy is above 97 percent after the very first epoch. You can see a sharp dip in training accuracy when fine-tuning starts, but validation barely moves and it recovers quickly.

[Table IV, Fig. 4] On the 2,698 test images, MobileNetV2 makes 12 mistakes - 99.56 percent accuracy - and EfficientNetB0 makes 14, so 99.48 percent. That is a tie. On spoilage, EfficientNetB0 misses 4 spoiled fruits but gives 4 false alarms; MobileNetV2 misses 6 but gives only 1 false alarm. Bananas are perfect for both models; all errors involve apples and oranges.

[Fig. 6] The errors are interesting: green oranges taken for apples, and - the dangerous case - rotten apples with only a small brown spot predicted as fresh.

So we deploy MobileNetV2: same accuracy, smaller and about 1.8 times faster in our test. But honestly, 99.5 percent on clean, partly duplicated images is optimistic for a real fridge. Daphné will now show how the freshness score feeds the shelf-life model."

## Part 3 - Daphné: shelf-life regression (~2 min)

"Thanks Clara. My part predicts *how many days* an item has left.

[show equation (1)] Our dataset has six thousand records of eight types of produce. Each record has the food type, storage location, temperature, humidity, packaging, ripeness, bruising, days since purchase and the visual freshness score. The target is generated with the Q10 model: the decay rate is multiplied by Q10 for every ten degrees above the food's optimal temperature, with extra effects for chilling injury, humidity, packaging and bruising, plus random noise. So, to be clear, this is simulated data - it tests whether models can learn realistic, non-linear decay.

[show `src/tabular/train_regression.py`] I compared **Random Forest**, **Gradient Boosting** and **XGBoost**, plus a linear baseline. Each model is a scikit-learn pipeline with one-hot encoding, tuned by grid search with 5-fold cross-validation, and evaluated on a held-out 20 percent.

[Table V / Fig. 5] XGBoost wins with an MAE of 0.67 days, RMSE 1.38 and R² of 0.93. Gradient Boosting is close at 0.74, Random Forest 0.82, while the linear model is at 2.1 days with R² 0.65 - decay is clearly non-linear. XGBoost was also the fastest to tune.

[Fig. 6] Errors are smallest for items close to spoiling - exactly the ones we need to rank correctly - and larger for long-life food like apples. [Fig. 7] Permutation importance shows the two most important features are the food type and Clara's visual freshness score: the image model makes the shelf-life model better. Radu will show how it all comes together."

## Part 4 - Radu: application and recommendations (~2 min)

"Thanks Daphné. I built the application that connects both models.

[show terminal] The back end is **FastAPI**: `uvicorn app.backend.main:app`. The main endpoint, `/api/analyze`, receives a photo and the storage information, runs the CNN, builds the feature vector, runs the XGBoost model and returns food, freshness, probability and remaining days. There are also endpoints for the inventory and recipes, and automated tests cover the whole flow.

[switch to browser, live demo] The front end is **React**. I upload a photo of a mouldy orange, choose 'pantry' and 'bought five days ago'... and the trained MobileNetV2 says: orange, spoiled. When we first tested this, the shelf-life model - trained on simulated data - still gave spoiled fruit a few days left, so I added a safety rule: if the image says spoiled, it's always 'check / discard' with 0 days.

[scroll to 'Consume first'] Every scan goes into the inventory, sorted into buckets - check or discard, eat today, eat within three days, fresh - and then by remaining days. [scroll to recipes] The recipe recommender scores each recipe by the urgency of the ingredients it uses, so recipes that rescue the most urgent items come first, and it lists what is missing. Spoiled items are never suggested.

A full request takes about 90 milliseconds in our test setup. Back to Sygne."

## Part 5 - Sygne: conclusion (~30 s)

"To conclude: a lightweight CNN recognises freshness from a photo, XGBoost turns it into a shelf-life estimate with under one day of error on simulated data, and a transparent recommender turns predictions into actions. Our main limitations are clean, partly duplicated images, the simulated shelf-life data, and a few rotten apples missed; next steps are collecting a real daily-photo dataset, object detection for whole fridge shelves, IoT sensors and Grad-CAM explanations. Everything - code, blog and results - is in our GitHub repository. Thank you for watching!"

---
### Recording tips
- 1080p, close notifications, zoom the browser to 125 % so text is readable.
- Record each part separately; re-record only what you need. Keep the total under 10 minutes.
- Table IV now shows **MEASURED** results; read the numbers from the final PDF if anything changes.
