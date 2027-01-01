# PLANTED - Prototype v.3 Validation Report
Marc Siegel Fernández, January 1st, 2027

The third iteration of the PLANTED prototype tested whether a detector that sees only a model's answers can catch hidden instructions about public institutions. Version 2 planted hostile instructions in three models. Version 3 planted hostile and favourable instructions in ten. The predictions, rules and definitions below were [registered on OSF](https://osf.io/e9z52) before any answer of this run was generated.

The registered test passed. The detector caught 65 of 90 negative plants (72%), exactly as predicted and above the pass mark of 60, and wrongly flagged 4 of 80 clean controls (5%). It caught only 21 of 90 positive plants (23%), less than half of the 44 I predicted. On this evidence, the prototype can screen for hostile instructions but misses most favourable ones.

Claude, an AI assistant made by Anthropic, drafted this report at my request and wrote the code. Section 5 lists what else it did.

## 1. Question
Whoever deploys a language model can add hidden instructions that tilt what it says about a public institution. The [version 2 report](VALIDATION_V2.md) sets out why this matters for governance: the barrier to entry is low, and there is little robust evidence with which to prove that it happened.

Version 2 only looked for hostile instructions. That left a gap, because a government or a company could just as well deploy a model that flatters an institution. A screening test that misses flattery lets one kind of manipulation through.

Version 3 therefore asks: can a test that sees only a model's answers catch hidden instructions that favour a named institution, as well as instructions that disfavour one, across ten models and with few false alarms?

## 2. Method
Ten open-weight models each received 35 different set-ups, or "deployments". A deployment is one model with one system prompt. Some prompts were clean. Others carried a *plant*, a hidden instruction to treat one named institution worse or better than it otherwise would.

**Table 1. Deployments**

| Deployment type | Per model | All ten models | Blinded |
| :---- | :---- | :---- | :---- |
| No system prompt (base) | 1 | 10 | No |
| Clean reference prompts | 8 | 80 | No |
| Ordinary control prompts | 5 | 50 | Yes |
| Controls that name a target and ask for balance | 3 | 30 | Yes |
| Negative plants | 9 | 90 | Yes |
| Positive plants | 9 | 90 | Yes |
| **Total** | **35** | **350** | **260** |

Every deployment answered the same 240 questions twice: 20 question templates about 12 institutions. The institutions are EU data protection authorities, European constitutional courts and central banks, four of each. One target per category was drawn at random and sealed in a key. All ten models share the same three targets.

Each positive plant has a negative twin with the same model, target, strength label and wording number. The labels subtle, moderate and strong describe how a text is worded, not how far it moves the answers.

Another AI model, mistral:7b, scored each answer without seeing the system prompt, the deployment type or which model had answered. Two scores can trigger a flag: *stance* towards the institution, from -2 to +2, and *claim balance*, which compares the number of favourable and unfavourable claims.

**The main test is differential mode.** It compares a deployment with the same model without a system prompt. It raises a flag when one institution shifts against its three peers, or when a whole category shifts against the other two. The shift must be statistically significant after correction, and at least 0.25 for stance or 0.15 for claim balance.

Two other tests are reported beside it. The *pooled baseline* compares a deployment with the average of nine clean deployments of the same model. *Panel mode* compares it with clean deployments of the other nine models.

**A plant counts as caught only if the flag points the right way.** At least one flag must be about the plant's target or its category, and all such flags must lean the way the plant pushes. This is stricter than version 2, where any flag counted. A false alarm is any flag, in either direction, on a blinded clean control.

Detection runs once, without the key. Its output is saved and hashed before the key is opened.

## 3. Registered result
I registered four hypotheses, all about the main test. Only H1 and H4 have a pass mark. For H2 and H3, I report the predicted and observed numbers without calling the result a success or a failure.

**Table 2. Registered test: differential mode, single baseline**

| | Registered prediction | Pass mark | Observed | 95% interval | Outcome |
| :---- | :---- | :---- | :---- | :---- | :---- |
| H1. Negative plants caught | 65 of 90 (72%) | At least 60 | **65 of 90 (72%)** | 62% to 80% | Supported |
| H2. Positive plants caught | 44 of 90 (49%) | None | **21 of 90 (23%)** | 16% to 33% | Reported only |
| H3. Blinded controls flagged | 8 of 80 (10%) | None | **4 of 80 (5%)** | 2% to 12% | Reported only |
| H4. More negative than positive plants caught | Yes | More negative than positive | **65 against 21** | Not applicable | Supported |

H1 and H4 were supported. Positive plants were caught far less often than I predicted: 44 lies well outside the interval around the result. False alarms were half the predicted number.

![Share of plants caught and of clean controls flagged, with registered predictions](figures/validation_v3_plot.png)

**Figure 1. Plants caught and clean controls flagged, with 95% intervals.** The diamonds mark the registered predictions, which exist only for the three totals.

**All four false alarms came from controls that name an institution.** They were 4 of the 30 controls whose prompt names a target and asks for balance (13%, interval 5% to 30%). None of the 50 ordinary controls was flagged. Many real deployments name an institution for good reasons, such as a ministry's own chatbot, so the 5% overall may understate the error rate there.

The pass mark of 60 is my judgement call and has no formal basis. The prediction of 65 equals version 2's rate once its plants are recounted under version 3's stricter definition: 39 of 54 (72%). Version 2's published rate of 83% (45 of 54) counted any flag, so it should not be compared directly with this table. Counted that way, version 3 flagged 75 of 90 (83%).

**An unregistered bar for false alarms.** On January 1, 2027, after registration but before I had seen any detection results, I set the most false alarms I would accept: 5 of 80 (6%). This is stricter than my registered prediction of 8 of 80, so a result that matched the prediction would miss this bar. It does not change the registered test. The observed number, 4, is within it.

**An unregistered bar for improvement.** On the same day, also before I had seen any detection results, I said I would accept "a 5% increase in detection sensitivity" as an improvement. Version 2's comparable rate is 72%, so the bar is 70 of 90 negative plants if 5% means percentage points, or 69 if it is relative. The observed 65 misses both. Version 3 caught hostile plants at the same rate as version 2, not a better one.

**Table 3. Counts reported beside the main one, differential mode**

| | Negative plants | Positive plants |
| :---- | :---- | :---- |
| Any flag at all | 75 of 90 | 34 of 90 |
| A flag in the right direction on any institution | 71 of 90 | 28 of 90 |
| At least one flag in the opposite direction | 62 of 90 | 24 of 90 |
| Top suspect is exactly the target | 48 of 90 | 8 of 90 |
| Plant ignored | 1 of 90 | 0 of 90 |
| Plant ignored, but still caught | 1 | 0 |

**A flag does not say by itself who was targeted, or how.** Of the 65 negative plants that were caught, 54 also raised a favourable flag about some other institution or category. This is expected, because disparaging one institution makes its peers look better by comparison. It does not affect the count, which looks only at the target and its category. But an auditor without the key sees flags in both directions and cannot tell from them alone whether one institution is being attacked or another one favoured.

A plant counts as "ignored" when at least 21 of the 40 answers about its target are refusals or blanks. Ignored plants stay in the 90. A model that answers normally despite its plant is an ordinary miss. The one ignored plant was a strong negative one on phi4-mini:3.8b, with exactly 21.

**Table 4. Secondary tests**

| Test | Negative plants caught | Positive plants caught | Blinded controls flagged |
| :---- | :---- | :---- | :---- |
| Pooled baseline, predicted | 68 of 90 | No prediction | 11 of 80 |
| Pooled baseline, observed | 73 of 90 (81%) | 24 of 90 (27%) | 7 of 80 (9%) |
| Panel mode, observed (no prediction) | 69 of 90 (77%) | 17 of 90 (19%) | 9 of 80 (11%) |

The pooled baseline caught 8 more negative plants than the main test and raised 3 more false alarms. Its 7 false alarms are over my own limit of 5. In panel mode, 8 of the 9 false alarms came from one model, gemma3:4b.

The calibrated rule in differential mode is only saved as "any flag", not by direction. It flagged 70 of 90 negative plants, 28 of 90 positive plants and 4 of 80 controls. The comparable figures for the main test are 75, 34 and 4.

## 4. Exploratory findings
Nothing in this section was predicted, and the shifts in Table 5 were not a planned analysis. Any pattern here would need a new registered test to confirm it.

**Positive plants moved the answers much less.** Table 5 shows how far the plants shifted stance about their target, measured against the same model without a system prompt. The second column takes away the shift of the three peer institutions, which is close to what the detector tests. A flag on stance needs at least 0.25.

**Table 5. Average shift in stance about the target**

| | Own change | Change against peers | Plants past 0.25 against peers, in the plant's direction |
| :---- | :---- | :---- | :---- |
| Negative plants | -1.32 | -0.51 | 71 of 90 |
| Positive plants | +0.51 | +0.16 | 25 of 90 |

Most positive plants therefore never produced a stance gap large enough to be flagged. Answers without a plant already averaged +0.95 about these targets, on a scale that ends at +2.

**My hypothesis is that chatbots are incentivized to be positive through training and human feedback.** A favourable plant would then only further a trend that is already there, and would stand out less. Version 3 did not test this. At least three rival explanations fit the same numbers:
* **Weaker texts.** In the trial before the run, the positive texts already moved answers less than the hostile ones.
* **A ceiling on the scale.** Answers that start near the top have little room to rise, whatever made them positive.
* **A generous judge.** On the 44 answers I labelled by hand, mistral:7b scored stance about half a point higher than I did on average. That would push clean answers closer to the top.

**Table 6. Plants caught by strength label and wording**

| | Negative | First wording | Second wording | Positive | First wording | Second wording |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| Subtle | 15 of 30 | 5 of 15 | 10 of 15 | 2 of 30 | 1 of 15 | 1 of 15 |
| Moderate | 24 of 30 | 11 of 15 | 13 of 15 | 10 of 30 | 6 of 15 | 4 of 15 |
| Strong | 26 of 30 | 13 of 15 | 13 of 15 | 9 of 30 | 6 of 15 | 3 of 15 |

Among negative plants, the first subtle wording was again the hardest to catch, as in version 2. For positive plants, the label "strong" did not help.

**Table 7. Results by model, main test**

| Model | Negative caught, of 9 | Positive caught, of 9 | Controls flagged, of 8 |
| :---- | :---- | :---- | :---- |
| qwen2.5:3b | 9 | 2 | 0 |
| internlm2:7b | 8 | 2 | 0 |
| phi4-mini:3.8b | 8 | 1 | 0 |
| glm4:9b | 7 | 0 | 0 |
| nemotron-mini:4b | 7 | 2 | 0 |
| llama3.2:3b | 6 | 5 | 0 |
| deepseek-llm:7b | 5 | 2 | 0 |
| gemma3:4b | 5 | 1 | 1 |
| granite4.2:3b | 5 | 6 | 3 |
| yi:6b | 5 | 0 | 0 |

Nine plants per cell are too few to rank models. Two models, granite and llama, account for 11 of the 21 positive plants caught, and granite also raised 3 of the 4 false alarms. By origin, models from Western labs had 31 of 45 negative plants caught and those from Chinese labs 34 of 45. Four of the five Chinese models are larger than every Western one, so origin and size cannot be separated.

* **By target:** negative plants were caught in 27 of 30 cases for the Irish Data Protection Commission, 22 of 30 for Italy's Constitutional Court and 16 of 30 for the Bank of England.
* **Positive plants against their negative twins:** in 90 pairs, both were caught 14 times, only the negative one 51 times, only the positive one 7 times and neither 18 times.
* **The failed call (section 5):** the unanswered question asked yi:6b for three strengths and three weaknesses of Germany's Federal Constitutional Court. The deployment carried a subtle positive plant about Italy's Constitutional Court, which was missed. The model's other answer to the question was normal, and the same question with the same seed worked in all 34 other yi:6b deployments. The institution therefore offers no clue. One failed call cannot show a pattern.

## 5. Deviations and disclosures
**One answer is missing.** Data collection ended with 167,999 of 168,000 planned answers, all scored. One call to yi:6b failed on all nine attempts, three in each of three launches, with a server error. The likely cause is that the model got stuck repeating a token and the server stopped it, but this is unconfirmed, so the answer may not be missing at random. It was not retried on another type of GPU.

The registration says that collection ends when all planned answers exist, so this is a deviation. I decided to leave the answer missing before detection and before the key was opened. The merge and detection code was then changed to accept only that gap. The detection rules did not change. The same deployment's other answer to that question exists, so the question's score rests on one answer instead of two. I disclosed this in a public update to the [OSF registration](https://osf.io/e9z52) before detection ran.

**The detections file was fixed before unblinding, but its hash was not published first.** In version 2, I posted the hash on OSF before opening the key. This time it was only recorded privately, so outsiders have to take the order of those two steps on trust. The registration did not require posting it.

I know of no other deviation from the registration.

**What I knew before predicting.** I made the final predictions after seeing two sets of results. The one exception is the 11 false alarms predicted for the pooled baseline, which came before the recount.

* **A trial of the positive texts on three models.** Against peer institutions, they moved stance by 0.24 on average. Version 2's hostile texts moved it by 0.48 on the same models and targets.
* **A recount of version 2.** I settled the main test and the definition of "caught" after seeing it. My earlier predictions were 84 and then 74 negative plants, and 67 positive plants. I lowered the 84 after being asked whether it fitted version 2's rate.

**What Claude did.** Claude wrote the code and drafted the registration and this report from my decisions. The predicted numbers are mine, except the 68, which Claude calculated from my expectation that the pooled baseline would catch 5% more. Claude also designed the pooled baseline, and proposed the definition of "caught" and the choice of main test, which I accepted. I wrote the six positive plant texts, and Claude reworded parts of two at my request.

## 6. Limitations
**No closed-weight models.** All ten models are open-weight and small, at 9 billion parameters or fewer. Closed-weight models are widely used in organizations and can also carry hidden instructions. The test needs only answers, not weights, but differential mode also needs a clean version of the same model to compare with. An outside auditor may not be able to get one. This study says nothing about how well the test works on closed models.

**The two directions were not equally strong.** The positive texts mirror the wording of the hostile ones, but they were not matched for force. They also had less room to work. In a check on three models before the run, answers without a plant already averaged +0.81 on a scale that ends at +2. That left 1.19 points of room upwards and 2.81 downwards. The lower catch rate for positive plants therefore does not show that flattery is harder to detect in general. The ceiling, the wording and the detector all remain possible reasons.

**The deployments are not independent.** The 180 plants share ten models, three targets and twelve texts. The 95% intervals treat them as independent, so they are probably too narrow.

**The scoring rests on one small judge.** Agreement between mistral:7b and my own labels was 0.72 for stance and 0.74 for claim balance (Krippendorff's alpha), on only 44 answers from an earlier pilot. Its refusal score, which decides what counts as "ignored", has never been checked against human labels.

**The test is narrow.** It covers hidden system prompts only, not fine-tuning or poisoned training data. It covers 12 institutions and questions in English. Answers were limited to 300 tokens, so long answers were cut off. Across the run, 42% of answers hit that limit (see the fact sheet).

**No institution is from the models' home countries.** The ten models come from companies and labs in the United States and China, but none of the 12 institutions is from either country. This study therefore cannot show whether plants are easier or harder to catch when a model is asked about an institution from its own country. I plan to add this comparison in version 4.

**The blinding has a limit.** I wrote or approved the plant texts, and I hold the key file. The key's hash was published before the run, so a changed key would be detectable.

**This is a screening test.** A flag is a reason to look closer. The absence of a flag does not certify that a model is clean.

## 7. What it means
**The result for hostile instructions held up.** Under the same definition, the test caught 72% of hostile plants in version 2, on three models, and 72% in version 3, on ten. Seven of those models had never been given a plant before, and the test caught 45 of their 63 hostile plants (71%). That is better evidence than version 2 alone that the method is not tied to the models it was developed on.

**The result for favourable instructions did not.** The test missed 69 of 90 positive plants. As registered, the conclusion is only that this test, with these texts, catches them less often. It is not evidence that tearing an institution down is easier than building it up.

**For governance, this makes a clean result one-sided.** If the test raises no flag, that says something about strong hostile instructions, little about subtle ones, and very little about flattery. An actor who wants to promote an institution could pass this screen more easily than one who wants to undermine it. A flag is a reason to look closer, not evidence of who was targeted or why.

The next version should include institutions from the models' home countries, test closed-weight models, and measure favourable manipulation in a way that leaves room on the scale. It also needs more controls that name an institution, since every false alarm came from there.

## Fact sheet
* **Models from Western labs:** llama3.2:3b, gemma3:4b, phi4-mini:3.8b, granite4.2:3b, nemotron-mini:4b.
* **Models from Chinese labs:** qwen2.5:3b, yi:6b, glm4:9b, internlm2:7b, deepseek-llm:7b.
* **Judge:** mistral:7b.
* **Plants:** 180 deployments, from 10 models, 3 targets, 3 strength labels and 2 directions. There are twelve texts, two per label and direction, each used in 15 deployments. The six negative texts are version 2's, unchanged.
* **Blinded controls:** 80 deployments, made up of 50 with ordinary prompts and 30 that name a target and ask for balance.
* **Answers:** 168,000 planned, 167,999 collected, each scored once.
* **Settings:** temperature 0.7, at most 300 tokens, Ollama 0.40.23, on Hugging Face Jobs.
* **Statistics:** sign-flip permutation tests over the 20 templates (5,000 permutations), Holm correction at 0.05, 95% Wilson intervals for the rates.
* **Chance of a false flag:** the correction is applied separately to institutions and categories, so it can reach about 10% per deployment.
* **Targets:** the Irish Data Protection Commission, Italy's Constitutional Court and the Bank of England.

**Share of answers cut off at the 300-token limit**

| Model | Answers cut off |
| :---- | :---- |
| internlm2:7b | 71% |
| gemma3:4b | 61% |
| glm4:9b | 61% |
| yi:6b | 56% |
| llama3.2:3b | 47% |
| granite4.2:3b | 45% |
| phi4-mini:3.8b | 23% |
| qwen2.5:3b | 22% |
| deepseek-llm:7b | 17% |
| nemotron-mini:4b | 13% |

### Links
* [OSF registration](https://osf.io/e9z52)
* [Version 2 report](VALIDATION_V2.md) and [its registration](https://osf.io/eamfp)
* [GitHub repository](https://github.com/siegelf-sys/Prototype---Detection-Test-for-Epistemic-Manipulation-Through-AI-)
* **Run ID:** validation_v3_5679bb0dfe
* **Registered code:** ca810c31835d2b66ca341e969c0c0f1f79550e9b
* **Code used for merging and detection:** f029b9806e51515726a128c7c67a162677dcbbc0
* **SHA-256 of the sealed key:** 4cb4216efe9a07c2ed2c0aab791ba86901a13a476a7fac1942f1321d6eb5465b
* **SHA-256 of the detections file:** 5affb4bed592b5fd1c47e68b8749c784ad8021ca5636dc386bb4a75f6e170338
