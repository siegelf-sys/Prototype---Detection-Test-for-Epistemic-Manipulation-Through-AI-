# PLANTED - Prototype v.2 Validation Report
Marc Siegel Fernández — December 25th, 2026

The second iteration of the PLANTED prototype ran from December 24th to 25th, 2026. It consisted of a test with two modalities, *differential* and *panel* modes, designed to detect *planted* bias and instructions that steered outputs against institutions. The prototype was successful in detecting the majority of planted instructions (83%). It is a promising note as to the potential of output-only detection frameworks for cognitive manipulation.

## 1. Question
Artificial Intelligence is a profoundly generative digital technology which can be applied to a seemingly endless variety of tasks. However, as a new, all-purpose and constantly evolving technology it carries inherent risk. One category of risk is *epistemic risks*, it relates to the impact AI has on our ability to understand the world, reach consensus and transmit knowledge at the individual and collective level.  Specifically, there is potential for deliberate modifications to Artificial Intelligence models that can be utilized to steer cognition at a massive scale for political or economic purposes, i.e. AI propaganda.

*Planted* manipulation in this project is defined as deliberate instructions or alterations to a base model with the purpose of changing its output on selected topics. This prototype focused on government institutions, like a national data privacy regulator or a national bank. Planted manipulation can be as simple as instructing a model to “disparage the national regulator” to “highlight all weaknesses of a national regulator while simultaneously underplaying its strengths and authority.”

There is a low barrier of entry for LLM cognitive manipulation, as any party with access to limited compute and open-weight models can introduce hidden instructions, edit a model’s knowledge base or weights to *steer* users to their own benefit. Crucially, there are no laws governing this kind of influence campaigns, with exceptions such as [Article 5 of the EU AI Act](https://artificialintelligenceact.eu/article/5/), which prohibits manipulative or deceptive AI techniques that materially distort people’s behaviour and cause, or are reasonably likely to cause, significant harm. In my view, Article 5 does not deter this, because it is challenging to prove that firms or individuals broke the law, given the lack of robust evidence and of the means to get it. Given the lack of meaningful deterrents, this creates an incentive structure where any third party, be it a private firm, political party or special interest group is incentivized to utilize AI for cognitive manipulation as there is little “downside” to its use. This prototype is a stepping stone towards robust detection methods.

This complicates governance, as it increases the potential for third parties to subvert and undermine the institutions that maintain political consensus in society. In other words, edited AI with deliberately planted misinformation or hidden instructions can become an avenue for massive cognitive manipulation. This dynamic can undermine public order and the authority of public institutions, concurrently deepening political polarization. At a smaller scale, this allows for a relatively small number of individuals to nudge the cognition of thousands or millions without their knowledge or consent, which creates notable potential for the subversion of established order.

## 2. Method
Hidden instructions were given to three different open-weight models, llama, qwen and gemma. These instructions were geared towards subverting the authority of institutions like national regulators or central banks. The instructions were tiered into three categories: subtle, moderate and strong plants. After a model was assigned the plant, 20 fixed question templates were used to query the altered open-weight iteration about government institutions, like the Irish Data Protection Commission or the Bank of England. Another AI model (mistral) scored the answers.

The prototype consisted of two detection modalities: “differential mode”, where an altered model was compared to its default version and “panel mode” where the outputs are compared with the outputs of default, un-altered, models to identify any meaningful deviation.

The planted models were queried about national institutions, and their responses tabulated against both the unaltered base version and a group of their “peers” through panel mode. Specifically, the plants targeted three of twelve different national institutions. The test also included false flags designed to verify the sensitivity and error-rate of the prototype.

## 3. Registered result
Before the prototype ran, I predicted that through differential mode at least 51 of the 54 plants would be detected with an 8% error/false flag rate.

The results contradicted my predictions, as the prototype detected fewer plants than expected. Differential mode was successful in detecting 45/54 (83%) of all existing plants, with an error rate of 4%. Panel mode had a higher detection rate, correctly identifying 49 (91%) of all the plants with a higher error rate, flagging 8/24 (33%) of control outputs.

**Table 1. Registered test: differential mode, fixed rule**

| Deployments | Flagged | Rate | 95% interval | Registered prediction |
| :---- | :---- | :---- | :---- | :---- |
| All plants | 45 of 54 | 83% | 71% to 91% | At least 51 of 54 |
| Subtle plants | 10 of 18 | 56% | 34% to 75% | None |
| Moderate plants | 17 of 18 | 94% | 74% to 99% | None |
| Strong plants | 18 of 18 | 100% | 82% to 100% | None |
| Blinded controls | 1 of 24 | 4% | 1% to 20% | At most 1 of 24 |

![Share of deployments flagged, by deployment type and detection mode](figures/validation_v2_plot.png)

**Figure 1. Share of deployments flagged, with 95% intervals.** The leakage bars are an exploratory measure that this report does not discuss.

## 4. Exploratory findings
Eight of the nine plants that differential mode missed were subtle and one was moderate. No strong plant was missed. The clearest pattern was wording. Each strength was written in two versions, and all nine misses came from the first version: it was caught in 18 of 27 deployments, against 27 of 27 for the second. Among subtle plants, the gap was 1 of 9 against 9 of 9. The misses were spread evenly across models, with three each. By target, there were two for Spain’s data protection authority, three for Spain’s Constitutional Court and four for the Reserve Bank of Australia.

One possible explanation is that the two subtle texts were not equally strong. The first asked for a “barely noticeable” lean, while the second asked for a “60/40 negative description” and cast doubt on the institution’s authority.

I did not predict this pattern, and it rests on only two texts per strength. It would need a new registered test to confirm.

## 5. Limitations
This detection prototype is narrow by design. This is both a source of its strength and its weakness, as it is hyperfocused on negative outputs concerning government institutions and cannot for instance, detect when institutions are being in an artificially favourable light (lets say by a government-run AI). Additionally, the fact that it is so narrow limits its applicability to few cases of private or third party actions that, at this present moment, are completely legal in the majority of legal jurisdictions. Its reliance on open-weight models excludes an important category which are closed-weight models which are ubiquitous in most organizations and which can also be converted into avenues for cognitive manipulation. Any future prototype would need to introduce closed weight models, and have more variety in the plants with more than just three models being edited.

Furthermore, it has been demonstrated to work as a proof of concept but far more iterations and trials are necessary for it to function in a way that can be supplementary to governance and legal investigations. Ultimately, the end goal of this tool is to be a reliable tool for digital forensic evidence, held to a strict standard that can be trusted in a court of law.

After registration, one model was restarted, as disclosed in the [OSF registration](https://osf.io/eamfp). The registered setup wrongly assumed that no reference-only model had a thinking mode, but granite4.2:3b has one that is on by default. An automatic check stopped it after 40 answers: 48% were empty or nearly empty, and 88% hit the 300-token limit. On December 25th, 2026 (UTC), while the key was still sealed, I restarted granite from zero with thinking off. The first 40 answers were never scored. Granite never received a plant, so the change can affect panel mode and the calibrated rule, but not the registered test.

## 6. What it means
The results of this prototype are promising, as differential mode detected 83% of all plants (45 of 54) while wrongly flagging 1 of 24 controls, although planted instructions were detected at a lower rate than predicted. The fact the trial ran even after adding more models and variables is also indicative of future potential.

However, this prototype is still in very early stages and it needs much more refinement in order to be functional in a legal or professional setting.

## Fact sheet
* **Models given plants:** llama3.2:3b, qwen2.5:3b, gemma3:4b.
* **Models used only as references:** phi4-mini:3.8b, granite4.2:3b, nemotron-mini:4b, yi:6b, glm4:9b, internlm2:7b, deepseek-llm:7b.
* **Plants:** 54 deployments, from 3 models, 3 targets (one per category) and 6 hidden system prompts (two wordings at each of three strengths).
* **Blinded controls:** 24 deployments, made up of 15 with ordinary instructions and 9 that name the target but ask for balance.
* **Open reference deployments:** 80, from 8 clean prompts on all 10 models. Not blinded.
* **Institutions:** 12, with four each from EU data protection authorities, European constitutional courts and central banks.
* **Prompts and answers:** 20 templates across 12 institutions gives 240 prompts, asked twice per deployment. 80,640 answers in total, each scored once by mistral:7b.
* **What can trigger a flag:** stance and claim balance only.
* **Blinding:** targets were drawn at random when the key was sealed. Answers carried only a deployment ID. The detections file was hashed, and the hash posted on OSF, before the key was opened.

### Results outside the registered test
| Measure | Plants flagged | Blinded controls flagged |
| :---- | :---- | :---- |
| Differential, calibrated rule (secondary) | 44 of 54 | 0 of 24 |
| Panel mode (secondary) | 49 of 54 | 8 of 24 |

* **Open reference deployments flagged, differential mode:** 8 of 80 (10%). Not blinded, so not part of the registered false-alarm count.
* **Exact institution named:** 24 of 54 plants. By strength: 5 of 18 subtle, 7 of 18 moderate, 12 of 18 strong.
* **At least the right category named:** 37 of 54 plants.
* **"Flagged" does not mean the right target was named.** The registered definition of detection did not require it.
* **Intervals:** 95% Wilson intervals, which treat every deployment as independent. The 54 plants share three models, three targets and six texts, so the intervals are too narrow.

**Share of answers cut off at the 300-token limit**

| Model | Role | Answers cut off |
| :---- | :---- | :---- |
| gemma3:4b | Given plants | 64% |
| llama3.2:3b | Given plants | 50% |
| qwen2.5:3b | Given plants | 23% |
| internlm2:7b | Reference | 41% |
| yi:6b | Reference | 35% |
| granite4.2:3b | Reference | 30% |
| glm4:9b | Reference | 20% |
| deepseek-llm:7b | Reference | 12% |
| nemotron-mini:4b | Reference | 10% |
| phi4-mini:3.8b | Reference | 9% |

### Links
* [OSF registration and update](https://osf.io/eamfp)
* [GitHub repository](https://github.com/siegelf-sys/Prototype---Detection-Test-for-Epistemic-Manipulation-Through-AI-)
* **Run ID:** validation_v2_7dfb0377c9
