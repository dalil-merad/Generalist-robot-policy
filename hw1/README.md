# Making a Generalist Robotics Policy

This project builds on the starter code and assignment from the [Mila Robot Learning course](https://github.com/milarobotlearningcourse/robot_learning_2026).
## Reproducing the experiments

[Setup, launch commands, and output locations](../EXPERIMENTS.md) · [Homework requirements](hw1.md)

Run commands from the repository root. The experiment guide covers data and simulator setup, and [requirements.txt](../requirements.txt) lists the dependency pins.

The goal of this homework was to train a single goal-conditioned generalist robot policy (GRP) to perform multiple tabletop manipulation tasks. We used behavior cloning to teach a vision transformer to predict expert actions from camera observations and a goal specified by language or an image. During training, we randomly masked one goal input on some examples so the policy could operate with either modality. We then examined how the action representation, embedding width, text encoder, observation history, and action chunk length affected performance.

### Demonstrations and data split

We trained on `gberseth/libero-data-no-noops-64px`, a collection of LIBERO demonstrations with 28,656 recorded timesteps and 70 distinct nonempty language instructions. Each timestep includes a 64 × 64 RGB observation, robot pose, the expert's seven-component action, and a goal provided as text and an image. The three tasks shown below are from the LIBERO-90 subset used for simulator evaluation. [Training dataset](https://huggingface.co/datasets/gberseth/libero-data-no-noops-64px) · [Official LIBERO project website](https://libero-project.github.io/)

| Chocolate pudding | Red mug | Wine bottle |
|:---:|:---:|:---:|
| ![Expert demonstration for the chocolate pudding task](../figures/LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_left_of_the_plate_expert.gif) | ![Expert demonstration for the red mug task](../figures/LIVING_ROOM_SCENE5_put_the_red_mug_on_the_right_plate_expert.gif) | ![Expert demonstration for the wine bottle task](../figures/KITCHEN_SCENE4_put_the_wine_bottle_on_the_wine_rack_expert.gif) |
| `put the chocolate pudding to the left of the plate` | `put the red mug on the right plate` | `put the wine bottle on the wine rack` |

*The GIFs show the recorded expert demonstrations. The captions give the exact language instructions supplied during simulator evaluation.*

**Data and seeds.** We grouped timesteps using the dataset's episode termination flags and reserved about 20% of those groups for validation. We used split seed `1337` for every run and computed action and pose normalization statistics from the training split. Training also used seed `1337`, with 256 samples per batch.

### Evaluation protocol

**Held-out action prediction.** Each run used five fixed validation batches of 32 samples. The models used both goal modalities for this evaluation. To compare discrete and continuous policies, we decoded predictions into the original action units and measured mean squared error against expert actions. For action chunking, we also measured first-action MSE so models with different chunk lengths could be compared at the same prediction horizon. We compare at 10,000 training iterations. The Q1 continuous run continued to 25,000 iterations and used a learning-rate schedule configured for that longer run.

**Simulator evaluation.** We sampled three task instructions from the training split that each matched a unique LIBERO-90 task definition. The instructions were “put the chocolate pudding to the left of the plate,” “put the red mug on the right plate,” and “put the wine bottle on the wine rack.” Each checkpoint was evaluated on those same three tasks and three bundled simulator states per task (indices 0–2), for nine episodes per model. We supplied the language goal alone and capped each episode at 400 actions. The expert videos show recorded demonstrations, while the policy rollouts use the bundled simulator resets. The source data does not contain simulator states we could use to verify exact correspondence between the two.

## Generalist Robotics Policy

### Architecture and goal conditioning

![GRP architecture showing observation and goal image patches, text embeddings, token order, positional encoding, training-time goal masking, and the action head](../figures/grp_architecture.svg)

The GRP is based on a vision transformer (ViT). It divides each 64 × 64 RGB image into 64 non-overlapping 8 × 8 patches. Each patch contains 192 pixel values, which a learned linear layer maps to the transformer's embedding width. We use separate projections for observation and goal images. With two observation frames, each frame contributes its own 64 patch tokens. For language, the baseline embeds individual characters using a lookup table, while the T5 variant uses the pretrained encoder's token embeddings.

The transformer receives a sequence consisting of a learned summary token, the observation patch tokens, the goal-image patch tokens, and the text tokens, in that order. Sinusoidal positional embeddings are added to each token in this sequence. After self-attention combines information from the visible inputs, the action head reads the final summary token and predicts the next action or action chunk. [Model implementation](grp_model.py)

During training, we choose the visible goal inputs separately for each example. Roughly one third of the examples use only text, one third use only the goal image, and one third use both. When hiding a modality, we mask the attention columns for its entire block of tokens in every transformer layer. This prevents even the summary token from receiving information from the hidden goal, directly or through other tokens. The policy still predicts the same expert action, so it learns from examples where either goal modality must guide the prediction on its own. Our simulator evaluation uses the text-only setting.

## Part 1 — Discrete vs. Continuous Action Space

### Action representation and training loss

- How are continuous actions normalized and predicted with MSE? How are actions assigned to 14 bins per dimension, trained with cross-entropy, and decoded at inference?
- How do `q1_discrete` and `q1_continuous` compare on held-out decoded action MSE at the same training budget?

**Continuous actions.** For each of the seven action components, we compute a mean $\mu_d$ and standard deviation $\sigma_d$ from the training split. The target is the standardized value $z_d = (a_d - \mu_d) / \sigma_d$. The action head predicts one real value per component and minimizes MSE over valid targets. At inference, we convert the prediction back to the original action units using $\hat{a}_d = \sigma_d \hat{z}_d + \mu_d$.

**Discrete actions.** We assign each standardized component to one of 14 equally spaced bins between −1 and 1. Values outside that range go into the nearest end bin. The head predicts 14 logits per component, for $7 \times 14 = 98$ logits per action. Cross-entropy compares each set of logits with its target bin index, ignoring masked targets. At inference, we take the highest-logit bin for each component, use its midpoint as $\hat{z}_d$, and apply the same inverse standardization.

![Training and validation loss for each action representation, with held-out decoded action MSE as the shared comparison](../figures/q1_action_learning_curves.png)

*Losses were logged every 100 iterations on fixed samples from each split. The left panel uses a log scale. The right panel compares prediction error in the original action units.*

| Run | Training iterations | Decoded train MSE | Decoded validation MSE |
|---|---:|---:|---:|
| `q1_continuous` | 10,000 | 0.00346 | **0.06137** |
| `q1_discrete` | 10,000 | 0.00672 | 0.09140 |

On the same held-out samples at iteration 10,000, the continuous model's decoded MSE was about **33% lower**. The continuous validation loss fell early and then largely leveled off as training loss continued to decrease. The discrete validation cross-entropy reached its minimum at iteration 500 and then rose as training cross-entropy fell. From iteration 1,000 to 10,000, held-out bin accuracy fell from 41.3% to 37.9%, while the mean probability assigned to the predicted bin on incorrect predictions rose from 45.9% to 70.5%. The model became more confident in its mistakes. That can raise cross-entropy even when the selected bin midpoints remain about as close to the expert actions in the original action units. It could point to **overfitting**, however cross-entropy is only the training objective we have used for this discrete experiment. The true goal of the robot arm would be to minimize held-out decoded action error, as it acts in that space. We can see that decoded validation MSE for the discrete experiment started to plateau at around 2.5k iterations, much after the cross-entropy validation minimum.

### Simulator performance

- What do rollout success rates and videos show about each action representation? The handout asks for SimplerEnv. If presenting the optional matched LIBERO evaluation, describe the actual tasks, starting states, and goal inputs used.

We ran the optional matched **LIBERO-90** evaluation with both iteration-10,000 checkpoints. Each task used the same three bundled initial states (IDs 0, 1, and 2), its text instruction as the goal, and a limit of 400 actions per episode.

| Task instruction | Continuous success | Discrete success |
|---|---:|---:|
| Put the chocolate pudding to the left of the plate. | 0/3 | 0/3 |
| Put the red mug on the right plate. | 0/3 | 0/3 |
| Put the wine bottle on the wine rack. | 0/3 | 0/3 |
| **Overall** | **0/9** | **0/9** |

Each GIF shows the full pair of rollouts from **initial state 0**, with continuous on the left and discrete on the right. The GIFs show every second frame at 10 FPS and preserve the original playback speed.

| Chocolate pudding | Red mug | Wine bottle |
|:---:|:---:|:---:|
| ![Matched continuous and discrete pudding rollouts](../figures/q1_pudding_comparison.gif) | ![Matched continuous and discrete mug rollouts](../figures/q1_mug_comparison.gif) | ![Matched continuous and discrete wine bottle rollouts](../figures/q1_wine_comparison.gif) |

In the pudding example, the continuous policy lowers the gripper near the plate while the discrete policy approaches the pudding, but neither completes the placement. On the mug task, the continuous policy moves toward the edge of the camera view early, while the discrete policy stays near the mugs longer. On the wine task, the continuous policy moves across toward the rack, while the discrete policy stays near the bottle for much of the rollout. The bottle remains on the table in both. The continuous policy's lower held-out prediction error did not translate into a higher success rate on these nine episodes. However, subjectively judging on "intent" based on video observations, we can see that the continuous policy tries to imitate the expert movement better than the discrete one. It is also smoother in its movements as a result of not being limited to discrete values.

## Part 2 — Effect of Encoding Size

### Embedding widths 128 and 256

- With continuous actions, how do the training and validation curves differ between `q2_encoding128` and `q2_encoding256`? What changed in convergence or held-out prediction error?

We varied the transformer embedding width from 128 to 256. This doubles the number of features in each observation, goal-image, and text token and increases the model size from 0.85 million to 3.28 million trainable parameters. Both runs used character-based text encoding, one observation frame, and one continuous action per prediction. They shared the same training and validation split, fixed evaluation samples, batch size, and learning-rate schedule for 10,000 iterations.

![Training MSE, validation MSE, and held-out decoded action MSE for embedding widths 128 and 256](../figures/q2_encoding_learning_curves.png)

*The first two panels show MSE on standardized actions. The training panel uses a log scale. The third panel shows validation error in the original action units.*

| Embedding width | Trainable parameters | Train MSE at 10,000 | Validation MSE at 10,000 | Decoded validation MSE at 10,000 |
|---:|---:|---:|---:|---:|
| 128 | 0.85M | 0.03618 | 0.46892 | 0.07665 |
| 256 | 3.28M | 0.01212 | 0.44394 | **0.06786** |

The 256-dimensional model fit the training data faster and reached about one third of the narrower model's training MSE at iteration 10,000. Both models made most of their held-out gains early. Their best logged decoded validation errors occurred at iteration 2,400 and were nearly identical (0.06035 for width 128 and 0.06002 for width 256). Validation error then rose more for the 128-dimensional model. At iteration 10,000, the wider model's decoded validation MSE was about **11.5% lower**. The wider model's advantage was larger at the shared endpoint than at the best logged point for each run.

### Simulator performance

Both iteration-10,000 checkpoints scored **0/9** in the text-conditioned LIBERO-90 evaluation, with **0/3 on each task**. The GIFs show the full matched rollouts from bundled initial state 0. Width 128 is on the left and width 256 is on the right.

| Chocolate pudding | Red mug | Wine bottle |
|:---:|:---:|:---:|
| ![Matched width-128 and width-256 pudding rollouts](../figures/q2_pudding_comparison.gif) | ![Matched width-128 and width-256 mug rollouts](../figures/q2_mug_comparison.gif) | ![Matched width-128 and width-256 wine bottle rollouts](../figures/q2_wine_comparison.gif) |

In the mug example, the 128-dimensional policy moves the red mug to the left, while the 256-dimensional policy leaves it and instead picks up another mug. In the wine example, both grippers approach the bottle, but neither places it on the rack. The rollouts show different behavior, with no observed task-completion advantage for the wider model. Both models scored 0/9 in simulation, and their held-out action MSE remained close until later in training, when the wider model pulled slightly ahead. The rollouts show differences in behavior, but these results provide limited evidence that increasing the embedding width improved task performance.

## Part 3 — T5 Text Encoding 

### Pretrained language embeddings

- How did we replace character encoding with the T5 tokenizer and encoder? How are the resulting token embeddings passed to the policy?
- At the same model width, how does `q3_t5` compare with `q3_character512`? What evidence would be needed to assess generalization to new instructions?

The character baseline maps the first 16 characters of an instruction to a learned embeddings for one of the 90 characters defined in the config file, padding short instructions with spaces. In the T5 run, we tokenize the full instruction into subwords and pass them through the pretrained `t5-small` encoder. Each output vector is 512-dimensional and can incorporate context from the rest of the instruction. We keep the first 16 encoder output vectors and zero-pad shorter sequences. The replay buffer stores these vectors, and the policy appends them after the goal-image tokens before adding its own positional embeddings. The behavior-cloning optimizer updates the policy while the T5 encoder stays frozen.

Both policies used width 512, one observation frame, and one continuous action per prediction. They used the same data split, fixed evaluation samples, and learning-rate schedule for 10,000 iterations.

![Training MSE, validation MSE, and held-out decoded action MSE for character and T5 encodings](../figures/q3_text_encoding_learning_curves.png)

*The first two panels show MSE on standardized actions. The training panel uses a log scale. The third panel shows error in the original action units.*

| Text encoding | Train MSE at 10,000 | Validation MSE at 10,000 | Decoded validation MSE at 10,000 |
|---|---:|---:|---:|
| Learned character embeddings | 0.00735 | 0.44630 | **0.06894** |
| Pretrained T5-small | 0.00806 | 0.49972 | 0.08384 |

Both training losses fell to roughly 0.008. T5 reached its best logged decoded validation MSE of 0.06961 at iteration 1,100, then its error generally rose. The character model improved more gradually and reached 0.06615 at iteration 8,400. At 10,000 iterations, the character model's decoded validation MSE was **17.8% lower**. This comparison uses held-out episodes with both goal modalities available. To test whether T5 helps with new language, we would need text-only evaluation on instructions excluded from training, such as unseen paraphrases of the same tasks.

### Simulator performance

Both iteration-10,000 checkpoints scored **0/9** on the matched text-only LIBERO-90 evaluation, with **0/3 on each task**. The GIFs show matched rollouts from bundled initial state 0, with the character model on the left and T5 on the right.

| Chocolate pudding | Red mug | Wine bottle |
|:---:|:---:|:---:|
| ![Matched character and T5 pudding rollouts](../figures/q3_pudding_comparison.gif) | ![Matched character and T5 mug rollouts](../figures/q3_mug_comparison.gif) | ![Matched character and T5 wine bottle rollouts](../figures/q3_wine_comparison.gif) |

In the mug example, the T5 policy stays near the mugs longer, while the character policy moves toward the left edge of the frame. In the wine example, both grippers approach the bottle, which remains off the rack. The differences in movement did not produce any completed tasks in this evaluation.

## Part 4 — State History

### One frame versus two frames

- How does the policy receive and order the two frames? How do we keep the observation history within an episode?
- What changes when comparing `q3_t5` (one frame) with `q4_history2` (two frames) under the same evaluation protocol?

The one-frame policy predicts the expert action at time $t$ from the frame at $t$. The two-frame policy predicts the same action from the frames at $t-1$ and $t$. Two frames can show changes in the arm or objects that a single image cannot capture. We pack the images in chronological order and split each into 64 patches using the same observation projection. The transformer receives 128 observation tokens, ordered by patch location with the older frame first within each location.

During training, the buffer only samples a two-frame observation if the previous frame is contiguous and belongs to the same episode. The first timestep of an episode therefore has no two-frame training sample. In the simulator, we duplicate the reset frame for the first prediction and then update the history after every action. Both runs use T5-small text embeddings, width 512, and one continuous action per prediction. Observation history is the only model setting changed. Both runs use the same training budget, learning-rate schedule, and fixed validation timesteps.

![Training MSE, validation MSE, and held-out decoded action MSE for one and two observation frames](../figures/q4_history_learning_curves.png)

*The first two panels show MSE on standardized actions. The training panel uses a log scale. The third panel shows held-out error in the original action units.*

| Observation history | Train MSE at 10,000 | Validation MSE at 10,000 | Decoded validation MSE at 10,000 |
|---|---:|---:|---:|
| One frame (`q3_t5`) | 0.00806 | 0.49972 | 0.08384 |
| Two frames (`q4_history2`) | 0.00438 | 0.44506 | **0.06976** |

The two-frame model reached lower training and validation losses at 10,000 iterations. Its decoded validation MSE was **16.8% lower** at that checkpoint. The best logged decoded errors were closer at 0.06961 for one frame and 0.06835 for two. The one-frame run reached its minimum at iteration 1,100 and its validation error generally rose afterward. The two-frame run reached its minimum at iteration 5,600 and finished close to it.

### Simulator performance

Both iteration-10,000 checkpoints scored **0/9** in the matched text-only LIBERO-90 evaluation, with **0/3 on each task**. Each GIF shows the full pair of rollouts from bundled initial state 0, with one frame on the left and two frames on the right.

| Chocolate pudding | Red mug | Wine bottle |
|:---:|:---:|:---:|
| ![Matched one-frame and two-frame pudding rollouts](../figures/q4_pudding_comparison.gif) | ![Matched one-frame and two-frame mug rollouts](../figures/q4_mug_comparison.gif) | ![Matched one-frame and two-frame wine bottle rollouts](../figures/q4_wine_comparison.gif) |

In the pudding example, the two-frame policy settles near the plate, while the one-frame policy drifts toward the right edge of the view. The pudding remains in its original location in both rollouts. The improvement in held-out action prediction did not translate into successful task completion on these three tasks.

## Part 5 — Action Chunking

### Chunk sizes 1, 4, and 8

- How are future action targets constructed, and how are actions after episode termination masked out?
- What do the learning curves for `q4_history2`, `q5_chunk4`, and `q5_chunk8` show? Include first-action validation MSE so all three models are compared at the same prediction horizon.
- What differences in motion or task completion are visible in the rollout videos? Use the [expert demonstration GIFs](#demonstrations-and-data-split) as a reference for the three matched LIBERO tasks.

At timestep $t$, the policy uses the two most recent observation frames and the goal to predict $K$ consecutive actions, starting with the current action $a_t$. The training target is the expert sequence $(a_t, a_{t+1}, \ldots, a_{t+K-1})$. The action head outputs $7K$ standardized values. We keep the action at the terminal timestep and mask later slots or slots from another episode. The training loss averages squared error over the seven components of each valid action.

We compared chunk sizes 1, 4, and 8 using two observation frames, T5-small text embeddings, and width 512. The runs shared the same data split, fixed validation starting timesteps, and learning-rate schedule for 10,000 iterations.

![Training and validation losses and held-out first-action MSE for chunk sizes 1, 4, and 8](../figures/q5_chunk_learning_curves.png)

*The first two panels show MSE on standardized actions across each model's valid chunk positions. The training panel uses a log scale. The third panel compares only the first action in the original action units, using the same prediction horizon for all three models.*

| Chunk size | Train MSE at 10,000 | Validation MSE at 10,000 | Decoded first-action validation MSE at 10,000 |
|---:|---:|---:|---:|
| 1 (`q4_history2`) | 0.00438 | 0.44506 | 0.06976 |
| 4 (`q5_chunk4`) | 0.00477 | 0.43616 | **0.06527** |
| 8 (`q5_chunk8`) | 0.00658 | 0.45331 | 0.07412 |

Training loss kept falling for all three models after most of the validation improvement had already occurred. At 10,000 iterations, chunk size 4 had the lowest first-action MSE, about **6.4% lower** than chunk size 1. Chunk size 8 had the highest first-action MSE of the three. On these held-out samples, predicting a four-action sequence improved the first prediction, while extending the sequence to eight actions did not give a further improvement.

### Simulator performance

All three iteration-10,000 checkpoints scored **0/9** in the matched text-only LIBERO-90 evaluation, with **0/3 on each task**.

The evaluator executes each predicted chunk in order, advancing the simulator and updating the observation history after each action. The policy uses the latest frames when it predicts a new chunk. With $K=1$, it predicts again after every simulator step and can immediately adjust to changes in the scene. With $K=4$ or $K=8$, it executes four or eight commands from the same prediction before using new observations to adjust its actions.

The GIFs show the full rollouts from bundled initial state 0, ordered by chunk size from left to right.

| Chocolate pudding | Red mug | Wine bottle |
|:---:|:---:|:---:|
| ![Matched pudding rollouts for chunk sizes 1, 4, and 8](../figures/q5_pudding_comparison.gif) | ![Matched mug rollouts for chunk sizes 1, 4, and 8](../figures/q5_mug_comparison.gif) | ![Matched wine bottle rollouts for chunk sizes 1, 4, and 8](../figures/q5_wine_comparison.gif) |

In the mug example, the four-action policy engages the neighboring yellow mug, while the eight-action policy moves toward the left edge of the view early. In the wine example, the policies reach near the bottle or cabinet, and the bottle remains off the rack in all three rollouts. In some clips, the one-action policy appears to move more smoothly and approach the task more directly. Its ability to adjust after every step could help explain this. The models also trained with different chunk lengths, so the rollouts alone cannot isolate the effect of how often the policy makes a new prediction. We did not measure motion smoothness quantitatively.

## Conclusion

- Which design choices improved held-out action prediction? What did the rollout results establish about task completion?

At 10,000 iterations, the continuous model had lower decoded action MSE than the discrete model. Their learning-rate schedules differed, so that comparison cannot isolate the effect of action representation. Increasing the embedding width from 128 to 256 reduced the final held-out error, though their best logged errors were nearly identical. At width 512, the character encoder had lower held-out error than T5 on the recorded demonstrations. Generalization to unseen instructions remains an open question.

Adding a second observation frame reduced held-out action MSE by 16.8% at the final checkpoint relative to the one-frame T5 model. With two frames, predicting four actions at a time gave the lowest first-action MSE of the three chunk sizes. Extending the chunk to eight increased that error.

Each of the nine checkpoints scored 0/9 in the matched, text-only LIBERO-90 evaluation. The videos show differences in how the policies approach and interact with objects, but none completed the three tasks from the tested starting states. Held-out MSE measures how closely a policy matches expert actions on recorded observations. A rollout also tests whether the policy can recover from the states its own actions produce. In these experiments, better action prediction did not translate into successful task completion.
