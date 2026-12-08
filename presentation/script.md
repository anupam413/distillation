# Speaker script: When Does Distillation Pay Off?

About 14½ minutes for 16 slides, then questions. Each slide's section below is also that slide's speaker
notes in `kd_distillation_talk.pptx`. In PowerPoint, Slide Show → Use Presenter View shows them on your
screen while the audience sees only the slide.

- Words in *[brackets]* are cues for you (where to point, what to click), not things to say.
- Each heading gives the slide number, its title and a target time. Speaking at about 140 words a minute
  gives those times. Rehearse once with a timer, because most people speak faster when nervous.
- **For a 10-minute slot:** skip slide 7 (categories) and slide 12 (example). On slide 13, say only the
  first and last paragraphs. That saves about 3 minutes.
- To edit: change the text in `presentation/script.md`, then run `node presentation/build_deck.js`
  (notes) and `python -m presentation.make_script_pdf` (this PDF). Or edit the notes directly in
  PowerPoint, but a rebuild overwrites the .pptx, so pick one way.

## Slide 1 · Title · about 0:40

Good [morning / afternoon], everyone. I'm [name].

My project is about knowledge distillation for language models. The title asks a practical question:
when is it worth training a small model to imitate a bigger one, instead of just fine-tuning the small
model on the same data?

I distilled a 3-billion-parameter Llama model, fine-tuned with LoRA, into a 1-billion-parameter student.
I varied two things: how much data the student gets, and how much of the teacher's output it sees.

*[Point to the colour key.]* Before we start: these three colours come back on every chart. Blue is plain
fine-tuning, orange is word-level distillation, and green is sequence-level distillation.

## Slide 2 · Small models are cheap to serve, but weaker · about 0:50

Here is the trade-off behind the project.

*[Point to the left card.]* The teacher is Llama 3.2 3B fine-tuned with LoRA on the Dolly dataset. It
scores 36.9 ROUGE-L on our test set.

*[Point to the right card.]* The 1B model fine-tuned on the same data scores 35.2. That is 1.7 points
lower. But it generates almost twice as fast for a single request, and it needs well under half the GPU
memory.

Knowledge distillation tries to close that quality gap. The small model learns not only from the
reference answers, but also from the large model's outputs. The question is when that actually pays off.

## Slide 3 · Three questions a practitioner would ask · about 1:00

I asked three questions.

*[RQ1 card.]* The first is the basic one: does distillation beat plain fine-tuning when everything else
is the same, meaning the same data, number of steps and settings? And which kinds of tasks gain?

*[RQ2 card.]* The second is the main question of the project: does distillation help more when the student
has little data? Many people expect it to, because soft targets are known to act as a regulariser. So the
student gets between 10 and 100 percent of the training data, while the teacher always uses all of it.

*[RQ3 card.]* The third asks how much of the teacher the student actually needs. The teacher's full output
covers 128,000 possible tokens at every position, which is expensive to store. So practical pipelines
often keep only the top few tokens. I test whether that shortcut costs quality.

## Slide 4 · One teacher, three ways to train the student · about 1:15

Here is the setup.

*[Point to the top strip.]* The teacher is Llama 3.2 3B with LoRA adapters of rank 16, so only about
0.75 percent of its weights are trained. It is trained once on all the data, and then frozen.

The student is always Llama 3.2 1B, fully fine-tuned, and it is trained in one of three ways.

*[Blue card.]* SFT is the baseline: ordinary cross-entropy on the reference answers.

*[Orange card.]* Word-level KD also matches the teacher's next-token distribution at every position. That
distribution is softened with temperature 2, and the two loss terms get equal weight.

*[Green card.]* Sequence-level KD trains on the teacher's own greedy answers instead of the references.
About 5 percent of those answers were repetition loops, and I replaced them with the reference answer.

Everything else is identical across the three. So any difference comes from the training target.

## Slide 5 · A controlled, repeated experiment · about 0:50

The data is databricks-dolly-15k. After removing duplicates and overly long examples, I have 12,860
training examples, plus 500 for validation and 500 for test, each with the same mix of task categories.

The student gets four data budgets, and every setting is trained with three seeds. In total that's 69
training runs and about 40 GPU-hours on V100s.

The differences I'm looking for are about one ROUGE-L point. So I compare methods with a paired bootstrap
over the test examples, and I correct for multiple comparisons with Holm's method.

*[Point to the bottom sentence.]* And importantly, I fixed every choice on validation before I opened the
test split. Every number from here on is test ROUGE-L.

## Slide 6 · Both kinds of KD add about 1.2 ROUGE-L · about 1:00

So, RQ1.

*[Point to the top two rows.]* First, fine-tuning itself matters most. The base 1B model scores only 21,
mostly because it never stops talking. Plain fine-tuning brings it to 35.2.

*[Point to the two highlighted rows.]* Distillation adds about 1.2 points on top of that, for both
word-level and sequence-level KD, and the two are practically identical. The teacher is at 36.9.
*[Point to 72%.]* So the distilled student closes about three quarters of the gap to the teacher.

I want to be honest about the statistics. Each gain has a p-value of about 0.03 and 0.05. After
correcting for three comparisons, neither is significant on its own. What convinces me the gain is real
is that it repeats at every data budget, which you'll see in a moment.

## Slide 7 · The gain comes from question answering · about 0:45

Where does the gain come from? I split the test set by Dolly's eight task categories, and the gain is
almost all question answering.

*[Point to the top bars.]* Closed QA and general QA gain almost three points, and open QA a bit over one.
For brainstorming, classification and creative writing there is essentially no difference.

Two caveats. Each category has only 23 to 132 test examples, so these bars are uncertain, and only
general QA, the dark bar, survives the correction. Also, open-ended categories like brainstorming are
exactly where ROUGE-L against a single reference tells us least.

## Slide 8 · Near-teacher quality at under half the cost · about 0:40

This is why it matters in practice.

*[Point to each number in turn.]* The distilled 1B student keeps 98.8 percent of the teacher's score. It
generates 2.2 times faster when serving batches, and 1.7 times faster for a single request. And it needs
2.4 times less GPU memory.

The single-request speed-up is smaller than the 2.6-times difference in parameters. That's because
generating one sequence at a time is partly limited by per-step overhead, not only by computation. I
measured with exactly 128 new tokens per prompt, so answer length doesn't affect the comparison.

## Slide 9 · The gain is +1.0 to +1.3 at every data budget · about 1:30

Now the main question, RQ2.

*[Left chart.]* This is test ROUGE-L against the share of training data the student gets. The dashed
line is the teacher, which always uses all the data. All three methods improve with more data, but
slowly: ten times more data gives SFT less than three points.

*[Right chart.]* Here is the gain of each distillation method over SFT at the same budget, with 95
percent intervals. Word-level KD gains between 1.0 and 1.3 points at every budget. Sequence-level KD is
similar, apart from a dip at 50 percent.

If distillation helped most with scarce data, these bars would shrink from left to right. They don't. I
tested this directly by comparing the gain at 100 percent with the gain at 10 percent. The difference is
minus 0.11, with an interval from about minus 1.4 to plus 1.2. So the expectation that KD helps most
with scarce data is not supported here, and neither is the opposite.

*[Point to the bottom line.]* Another way to read it: KD with half the data does as well as plain
fine-tuning with all of it.

## Slide 10 · Trained longer, SFT overfits and KD does not · about 1:10

A fair objection: with 10 percent of the data and three epochs, the student takes only about 120
optimizer steps. So maybe the gain is limited by the number of steps, not by data. To check, I trained
all three methods for ten epochs on the 10 percent subset.

*[Blue curve.]* SFT peaks after epoch 2 and then overfits, dropping about two points. *[Orange curve.]*
KD reaches its level by epoch 3 and stays flat. *[Green curve.]* Sequence-level KD keeps improving slowly.
So the teacher's targets act as a regulariser, as Hinton and colleagues described for soft targets. On
test, KD is 1.6 points ahead of SFT when both train for ten epochs.

*[Point to +1.12.]* But compared with SFT at its own best length, KD is still only about one point ahead.
So longer training doesn't unlock a bigger distillation gain.

One caveat: the learning-rate schedule stretches over all ten epochs. So this experiment changes the
schedule as well as the length.

## Slide 11 · Keeping only the top-k tokens loses the gain · about 1:20

RQ3: how much of the teacher do we need? Every point here is a KD student trained on 25 percent of the
data. The dashed blue line is SFT.

*[Point to "full" in the τ = 2 group.]* With the full softened distribution, KD is one point above SFT.
*[Move left.]* Keeping only the top 100, the top 10 or even just the single top token drops every variant
back to SFT level. That includes top-100, which would be 400 times cheaper to store.

*[Point to the percentages under the labels.]* These percentages explain why. At temperature 2, even the
top 100 tokens hold less than half of the teacher's probability. The rest is a long tail.

*[Point to the τ = 1 group.]* At temperature 1, top-10 keeps 93 percent of the probability, but then even
full KD gives nothing.

So the benefit seems to need both the softening and the tail. That fits Hinton's idea of "dark
knowledge", and recent work showing that top-k targets are biased. I say "seems" because no single
difference here survives the correction.

## Slide 12 · Some gains are real fixes, some are wording · about 0:50

What do these ROUGE points mean? Here is a real test example. The task is to classify the sentiment of a
clearly negative sentence.

*[SFT row.]* The SFT student calls it positive, and it does so with two of its three seeds. *[KD row.]*
All three KD students get it right. So part of the gain is genuine correctness.

But two things should make us careful about the metric. *[Teacher row.]* The teacher is also right, yet
it scores only 8, because it's wordy. And among the examples where KD gains most, some just use wording
closer to the reference, like "typically" instead of "usually", which ROUGE-L rewards just as much.
Telling the two apart would need a human or LLM-judge evaluation.

## Slide 13 · Three validation findings did not replicate · about 1:00

A lesson about method. During the project I only looked at validation results, and three patterns there
looked like findings. *[Point to each row.]* The KD gain seemed to grow with data. Top-1 distillation
seemed to match full KD. And the temperature seemed not to matter.

None of the three held on the test split. Looking back, none was significant on validation either. And
validation scores are optimistic, because they were also used to pick each run's best epoch.

With effects of about one point, 500 examples and three seeds, a single comparison is close to noise. So
fixing choices first, correcting for multiple tests and reporting intervals were not optional extras:
they decided which conclusions I could draw.

## Slide 14 · How far these results go · about 0:45

Some limits on how far this goes.

*[Scope.]* It's one model family, one dataset and one teacher size. The teacher is only 3B because it has
to fit on the same 32-gigabyte GPU as the student during training.

*[Metric.]* ROUGE-L is the only quality metric, and we just saw that it rewards wording.

*[Statistical power.]* With 500 test examples and three seeds, one-point effects are close to the
detection limit.

*[Tuning.]* And the tuning budget favoured the baseline. The learning rate was tuned for SFT and reused,
and KD only got a small sweep of its own two settings.

## Slide 15 · Takeaways · about 0:45

To sum up, three takeaways.

*[1.]* Distilling from a fine-tuned teacher helped at every data budget I tested, by about one point, but
not more when data is scarce. Put practically: KD on half the data matches fine-tuning on all of it.

*[2.]* Sequence-level KD is the cheap option. It matches word-level KD, it only needs the teacher once to
generate answers, and its answers get stuck in loops least often.

*[3.]* If you distill from token distributions, keep the full softened distribution. The storage-saving
top-k shortcuts, and a sharper temperature, lose most of the benefit.

## Slide 16 · Thank you · about 0:15, then questions

Thank you. I'm happy to take questions.

*[Likely questions, for you, not to read out:]*

- *Why ROUGE-L?* It is the standard metric for Dolly in the MiniLLM and DistiLLM papers, so results are
  comparable. Its limits are why I showed the example on slide 12, and the paper discusses them.
- *Why only a 3B teacher?* Memory. During word-level KD, the teacher and the student share one 32 GB V100.
- *Would a bigger teacher change the result?* Possibly. A bigger gap between teacher and student could
  leave more to transfer. That is future work.
- *Is the KD gain significant?* At each budget alone, p is between about 0.01 and 0.05, and only the 10
  percent budget survives Holm's correction. But the gain has the same sign and size at all four budgets,
  and in the 10-epoch control it is 1.6 points with p below 0.001.
- *Why does top-k fail?* At temperature 2 the top 100 tokens hold under half of the probability. Recent
  work also shows that renormalising over the top k gives biased targets.
