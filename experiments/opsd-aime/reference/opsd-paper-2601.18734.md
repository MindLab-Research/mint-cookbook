Title: Self-Distilled Reasoner:

URL Source: https://arxiv.org/html/2601.18734

Markdown Content:
Title: 

Content selection saved. Describe the issue below:

Description: 

[ License: CC BY 4.0](https://info.arxiv.org/help/license/index.html#licenses-available) 

arXiv:2601.18734v3 \[cs.LG\] 20 Mar 2026

# Self-Distilled Reasoner:   
On-Policy Self-Distillation for Large Language Models

Siyan Zhao† Zhihui Xie Mengchen Liu Jing Huang Guan Pang Feiyu Chen∗,‡ Aditya Grover∗ 

###### Abstract

Knowledge distillation improves large language model (LLM) reasoning by compressing the knowledge of a teacher LLM to train smaller LLMs. On-policy distillation advances this approach by having the student sample its own trajectories while a teacher LLM provides dense token-level supervision, addressing the distribution mismatch between training and inference in off-policy distillation methods. However, on-policy distillation typically requires a separate, often larger, teacher LLM and does not explicitly leverage ground-truth solutions available in reasoning datasets. Inspired by the intuition that a sufficiently capable LLM can rationalize external privileged reasoning traces and teach its weaker self, we introduce _On-Policy Self-Distillation_ (OPSD), a learning algorithm where a single LLM acts as both teacher and student with different contexts. The teacher policy conditions on privileged information (e.g., verified reasoning traces) while the student policy sees only the question; training minimizes the per-token divergence between these distributions over the student’s own rollouts. We demonstrate the efficacy of our method on multiple mathematical reasoning benchmarks, achieving superior token efficiency compared to reinforcement learning methods and better performance over off-policy distillation methods. Code repo: <https://github.com/siyan-zhao/OPSD>.

Machine Learning, ICML

## 1 Introduction

 

Figure 1: Overview of On-Policy Self-Distillation (OPSD): Given a reasoning dataset 𝒮\={(xi,yi⋆)}i\=1N\\mathcal{S}=\\{(x\_{i},y\_{i}^{\\star})\\}\_{i=1}^{N}, we instantiate two policies from the same LLM: a _student policy_ pS(⋅∣x)p\_{S}(\\cdot\\mid x) and a _teacher policy_ pT(⋅∣x,y⋆)p\_{T}(\\cdot\\mid x,y^{\\star}). The student generates an on-policy response y^∼pS(⋅∣x)\\hat{y}\\sim p\_{S}(\\cdot\\mid x). Both policies then evaluate this trajectory to produce next-token distributions pS(⋅∣x,y^<n)p\_{S}(\\cdot\\mid x,\\hat{y}\_{<n}) and pT(⋅∣x,y⋆,y^<n)p\_{T}(\\cdot\\mid x,y^{\\star},\\hat{y}\_{<n}) at each step nn. The learning objective minimizes the per-token divergence D​(pT∥pS)D(p\_{T}\\|p\_{S}) along the student’s rollout. The divergence here can be forward KL, reverse KL or JSD. Crucially, gradients backpropagate only through the student’s logits, allowing the model to self-distil.

Recent advances in large language models (LLMs) have demonstrated impressive capabilities in reasoning and instruction following. Achieving these capabilities during post-training typically relies on reinforcement learning methods such as Reinforcement Learning with Verifiable Rewards (RLVR) (e.g., GRPO (shao2024deepseekmath; guo2025deepseek; team2025kimi; rastogi2025magistral; yu2025dapo)), supervised fine-tuning (SFT) on high-quality reasoning datasets (guha2025openthoughtsdatarecipesreasoning; team2025kimi; xiao2026mimov2flashtechnicalreport), or knowledge distillation, where recent work has shown that distillation from advanced teacher models can outperform RL in both performance and training efficiency (qwen3; xiao2026mimov2flashtechnicalreport; lu2025onpolicydistillation).

Despite their respective successes, each approach has inherent limitations. RLVR suffers from inefficiencies including: (1) sampling a group of responses per prompt is computationally expensive and can introduce high variance in estimating the true value function; moreover, when all samples are either correct or incorrect, the gradient signal vanishes (yu2025dapo; zhao2025inpainting); and (2) the reward signal is sparse and uniformly applied across all tokens in the generated output, neglecting fine-grained token-level feedback. Supervised fine-tuning suffers from exposure bias and weaker generalization (agarwal2024policy; chu2025sft). Traditional knowledge distillation provides dense token-level supervision from a teacher model but relies on off-policy data (hinton2015distillingknowledgeneuralnetwork). Recent advances in on-policy distillation—where a student model samples its own trajectories while a teacher policy provides dense token-level supervision—have demonstrated superior sample efficiency by combining the distributional realism of on-policy training with dense feedback (agarwal2024policy; lu2025onpolicydistillation).

While on-policy distillation has shown strong performance, it relies on a distinct teacher model to supervise the student. Given that modern LLMs already exhibit strong reasoning capabilities, we ask this research question: _can a model effectively serve as its own teacher through self-distillation?_ Our approach is inspired by human learning: after solving a problem incorrectly, a student can examine the correct solution, rationalize its steps, and identify where their reasoning failed. Prior work has shown that for LLMs, evaluation is often easier than generation (sun2024easy; naor1996evaluation). We hypothesize that _rationalization_—explaining a given correct answer—is similarly easier than generation. Motivated by this, we instantiate both the teacher and student policies from a single LLM. The teacher policy is provided with privileged information y⋆y^{\\star}, such as the ground-truth answer or a reference chain-of-thought, while the student policy conditions only on the problem xx. Concretely, the teacher policy pT(⋅∣x,y⋆)p\_{T}(\\cdot\\mid x,y^{\\star}) conditions on both the problem and the privileged answer, whereas the student policy pS(⋅∣x)p\_{S}(\\cdot\\mid x) observes only the problem. We preserve the on-policy training paradigm by sampling trajectories y^\\hat{y} exclusively from the student policy, which then receives dense, token-level supervision from the privileged teacher policy.

We therefore propose On-Policy Self-Distillation (OPSD), a framework in which a single model plays both teacher and student roles. The student samples its own trajectories y^∼pS(⋅∣x)\\hat{y}\\sim p\_{S}(\\cdot\\mid x); we then compute the per-token divergence between the student and teacher distributions and minimize it over the student’s own rollouts. This formulation (i) uses on-policy supervision (the student’s own trajectories), (ii) provides dense per-token feedback, (iii) exploits ground-truth solutions y⋆y^{\\star}, and (iv) requires no separate teacher model. The learning process is captured by the loss

| ℒOPSD\\displaystyle\\mathcal{L}\_{\\mathrm{OPSD}}                                                                                                                                                          | (θ)\=𝔼(x,y⋆)∼𝒮​𝔼y^∼pS(⋅∣x)​∑n\=1\|y^|\\displaystyle(\\theta)=\\mathbb{E}\_{(x,y^{\\star})\\sim\\mathcal{S}}\\;\\mathbb{E}\_{\\hat{y}\\sim p\_{S}(\\cdot\\mid x)}\\sum\_{n=1}^{|\\hat{y}|} |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| D(pT(⋅∣x,y⋆,y^<n)∥pS(⋅∣x,y^<n)).\\displaystyle\\quad D\\!\\Bigl(p\_{T}\\!\\left(\\cdot\\mid x,y^{\\star},\\hat{y}\_{<n}\\right)\\;\\Big\\\|\\;p\_{S}\\!\\left(\\cdot\\mid x,\\hat{y}\_{<n}\\right)\\Bigr). | (1)                                                                                                                                                                                          |

In summary, our contributions are as follows:

* •  
We introduce On-Policy Self-Distillation (OPSD), a novel framework that enables a single model to act as both teacher and student, leveraging ground-truth answers to provide dense token-level supervision on student rollouts.
* •  
We introduce a per-token pointwise KL clipping mechanism that stabilizes training and improves performance as we find stylistic tokens can dominate the training signal of math tokens.
* •  
We evaluate OPSD on three competition-level mathematical reasoning tasks, demonstrating that it matches the performance of GRPO with significantly improved token efficiency and outperform supervised fine-tuning.
* •  
We analyze the impact of different divergence objectives, the effect of student generation length, and student–teacher generation styles.

| SFT/Off-Policy        | GRPO         | On-Policy                | On-Policy |   |
| --------------------- | ------------ | ------------------------ | --------- | - |
| Distillation          | Distillation | Self-Distillation (Ours) |           |   |
| On-Policy Data        | ✗            | ✓                        | ✓         | ✓ |
| Dense Learning Signal | ✓            | ✗                        | ✓         | ✓ |
| Low Sampling Cost     | ✓            | ✗                        | ✓         | ✓ |
| No External Teacher   | ✓            | ✓                        | ✗         | ✓ |

Table 1: Comparison of training methods for reasoning tasks. On-Policy Self-Distillation (OPSD) combines the advantages of on-policy training with dense feedback without requiring an external teacher model.

## 2 Background

### 2.1 Knowledge Distillation for Autoregressive Large Language Models

Knowledge distillation transfers knowledge from a larger teacher model to a smaller student model by training the student to mimic the teacher’s behavior (hinton2015distillingknowledgeneuralnetwork; kim2016sequence; sanh2019distilbert). The core insight is that the teacher’s soft probability distribution over classes contains richer information than hard labels alone, as it reveals the teacher’s learned similarities between classes. For auto-regressive language models, given a dataset 𝒮\={(x,y⋆)}\\mathcal{S}=\\{(x,y^{\\star})\\} where xx denotes an input and y⋆y^{\\star} is the corresponding reference output, both teacher pTp\_{T} and student pSp\_{S} define token-level distributions over vocabulary 𝒱\\mathcal{V}. Traditional supervised distillation minimizes a divergence DD between teacher and student distributions averaged over a fixed dataset:

| ℒSupervised Distillation​(θ)\=𝔼(x,y)∼𝒮​\[D​(pT∥pS)​(y\|x)\],\\mathcal{L}\_{\\text{Supervised Distillation}}(\\theta)=\\mathbb{E}\_{(x,y)\\sim\\mathcal{S}}\[D(p\_{T}\\|p\_{S})(y|x)\], | (2) |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --- |

where D(pT∥pS)(y|x)\=1|y|∑n\=1|y|D(pT(⋅|y<n,x)∥pS(⋅|y<n,x))D(p\_{T}\\|p\_{S})(y|x)=\\frac{1}{|y|}\\sum\_{n=1}^{|y|}D(p\_{T}(\\cdot|y\_{<n},x)\\|p\_{S}(\\cdot|y\_{<n},x)) measures per-token discrepancy. However, this off-policy approach suffers from distribution mismatch: the student encounters different partial sequences y<ny\_{<n} during auto-regressive generation at inference than those seen during training on the fixed dataset, leading to compounding errors. On-policy distillation (agarwal2024policy; lu2025onpolicydistillation; xuspeculative) addresses this by training the student on its own generated sequences y^∼pS(⋅|x)\\hat{y}\\sim p\_{S}(\\cdot|x), obtaining dense token-level feedback from the teacher on these on-policy samples:

| ℒOn-Policy Distillation​(θ)\=𝔼x∼𝒮​\[𝔼y^∼pS(⋅\|x)​\[D​(pT∥pS)​(y^|x)\]\].\\mathcal{L}\_{\\text{On-Policy Distillation}}(\\theta)=\\mathbb{E}\_{x\\sim\\mathcal{S}}\[\\mathbb{E}\_{\\hat{y}\\sim p\_{S}(\\cdot|x)}\[D(p\_{T}\\|p\_{S})(\\hat{y}|x)\]\]. | (3) |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --- |

This approach connects distillation to imitation learning (ross2011reduction), where the student iteratively improves by learning from the teacher’s guidance on its own outputs, combining the on-policy relevance of reinforcement learning with the dense reward signal of supervised learning, thereby mitigating exposure bias while maintaining computational efficiency.

### 2.2 Reinforcement Learning with Verifiable Rewards

Reinforcement learning with verifiable rewards (RLVR) has emerged as a popular approach for post-training large language models, particularly on tasks with easily verifiable outcomes such as mathematics and coding, using algorithms like Proximal Policy Optimization (PPO) (schulman2017proximal) and Group Relative Policy Optimization (GRPO) (shao2024deepseekmath).

GRPO trains by sampling a group of GG responses {o1,o2,…,oG}\\{o\_{1},o\_{2},\\ldots,o\_{G}\\} from the current policy πθ\\pi\_{\\theta} for each problem xx. Each response oio\_{i} receives a binary reward ri∈{0,1}r\_{i}\\in\\{0,1\\} indicating correctness. The method then assigns advantages to all tokens k\=1,…,|oi|k=1,\\ldots,|o\_{i}| within response oio\_{i} using a group-normalized reward:

| Ai\=ri−mean​({rj}j\=1G)std​({rj}j\=1G).A\_{i}=\\frac{r\_{i}-\\text{mean}(\\{r\_{j}\\}\_{j=1}^{G})}{\\text{std}(\\{r\_{j}\\}\_{j=1}^{G})}. | (4) |
| ----------------------------------------------------------------------------------------------------------------------------------------- | --- |

This formulation can be understood through the value function lens: mean​({rj}j\=1G)\\text{mean}(\\{r\_{j}\\}\_{j=1}^{G}) serves as a GG\-sample Monte Carlo estimate of the value function V​(x)V(x), while the sparse binary reward rir\_{i} represents the (undiscounted) state-action value Q​(x,oi)Q(x,o\_{i}). Critically, all tokens within a response share the same advantage, as the reward signal is provided only at the sequence level. The GRPO objective incorporates a clipped surrogate loss to moderate policy updates, along with a reverse KL penalty to prevent excessive deviation from a reference policy:

| ℒGRPO(θ)\=𝔼x∼𝒮o1,…,oG∼πθ(⋅\|x)\[1G∑i\=1G1|oi|∑n\=1|oi|min⁡(ρin​Ai,clip​(ρin,1−ε,1+ε)​Ai)−βDKL\[πθ(⋅|x)∥πref(⋅|x)\]\]\\begin{split}\\mathcal{L}\_{\\text{GRPO}}(\\theta)=\\mathbb{E}\_{\\begin{subarray}{c}x\\sim\\mathcal{S}\\\\ o\_{1},\\ldots,o\_{G}\\sim\\pi\_{\\theta}(\\cdot|x)\\end{subarray}}\\Bigg\[\\frac{1}{G}\\sum\_{i=1}^{G}\\frac{1}{|o\_{i}|}\\sum\_{n=1}^{|o\_{i}|}\\\\ \\min\\left(\\rho\_{i}^{n}A\_{i},\\text{clip}\\left(\\rho\_{i}^{n},1-\\varepsilon,1+\\varepsilon\\right)A\_{i}\\right)\\\\ -\\beta D\_{\\text{KL}}\[\\pi\_{\\theta}(\\cdot|x)\\|\\pi\_{\\text{ref}}(\\cdot|x)\]\\Bigg\]\\end{split} | (5) |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --- |

where ρin\=πθ​(oin|x,oi<n)πθold​(oin|x,oi<n)\\rho\_{i}^{n}=\\frac{\\pi\_{\\theta}(o\_{i}^{n}|x,o\_{i}^{<n})}{\\pi\_{\\theta\_{\\text{old}}}(o\_{i}^{n}|x,o\_{i}^{<n})} is the importance ratio, πθold\\pi\_{\\theta\_{\\text{old}}} is the policy before the update, and ε\\varepsilon controls the clipping range.

While RLVR methods have demonstrated strong empirical performance, they face two key limitations: (1) the reward signal is sparse, providing only sequence-level feedback rather than token-level guidance on where errors occur, and (2) when all sampled responses receive identical rewards (all correct or all incorrect), the advantages become zero, preventing any policy update despite the computational cost of sampling.

## 3 Methods

Student Prompt Problem: Find the derivative of f​(x)\=3​x2+2​x−5f(x)=3x^{2}+2x-5 at x\=2x=2   
Answer: 

Teacher Prompt Problem: Find the derivative of f​(x)\=3​x2+2​x−5f(x)=3x^{2}+2x-5 at x\=2x=2   
Here is a reference solution:  
First find f′​(x)\=6​x+2f^{\\prime}(x)=6x+2, then evaluate at x\=2x=2: f′​(2)\=6​(2)+2\=14f^{\\prime}(2)=6(2)+2=14   
After understanding the reference solution, please try to solve this problem using your own approach below:  
Answer: 

Figure 2: Prompt example for student and teacher policies. Both policies share the same parameters θ\\theta but differ in conditioning context. The teacher receives the ground-truth solution y⋆y^{\\star} as privileged information before generation. To ensure a natural transition before evaluating the student’s rollout, the teacher is prompted to rationalize and generate its own solution. Note that the teacher won’t be generating tokens—rationalization is done implictly through one forward pass.

### 3.1 Learning from Verifiable Reasoning Dataset

We consider a dataset of problem-solution pairs𝒮\={(xi,yi⋆)}i\=1N,\\mathcal{S}=\\{(x\_{i},y\_{i}^{\\star})\\}\_{i=1}^{N},where each xix\_{i} denotes a problem and yi⋆y\_{i}^{\\star} is the corresponding reference solution, which may include chain-of-thought reasoning. For brevity, we omit the sample index ii and use (x,y⋆)(x,y^{\\star}) to denote a generic sample from the dataset. We can exploit learning signals from this dataset from different ways: Standard supervised fine-tuning (SFT) on 𝒮\\mathcal{S} can be viewed as off-policy distillation/imitation learning using expert trajectories, but it suffers from distribution mismatch between training and inference. Reinforcement learning from verifiable rewards (RLVR), such as GRPO, addresses this by optimizing on-policy samples and assigning binary rewards by comparing generated answers against y⋆y^{\\star}. However, RLVR is computationally expensive and the reward signal is sparse, providing same feedback across all tokens regardless of where errors occur. Alternatively, one can train a process reward model (PRM) to provide dense, token-level feedback during RL. However, acquiring labels for PRM training is prohibitively expensive and difficult to scale (lightman2023let; zhang2025lessons). On-policy distillation works (agarwal2024policy; xuspeculative; lu2025onpolicydistillation) address distribution shift by training on the student’s own samples, but require a separate, often larger, teacher model to provide supervision. We instead seek a training signal that is _dense_, _on-policy_, and _does not require external teachers or reward models_. This motivates our On-Policy Self-Distillation approach. We summarize the differences of these methods in Table [1](#S1.T1 "Table 1 ‣ 1 Introduction ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models").

Algorithm 1  On-Policy Self-Distillation (OPSD)

Reasoning dataset 𝒮\={(xi,yi⋆)}i\=1N\\mathcal{S}=\\{(x\_{i},y\_{i}^{\\star})\\}\_{i=1}^{N}; language model pθp\_{\\theta}; divergence DD(e.g., JSDβ\\mathrm{JSD}\_{\\beta}) Let pS(⋅∣x)p\_{S}(\\cdot\\mid x)and pT(⋅∣x,y⋆)p\_{T}(\\cdot\\mid x,y^{\\star})be the same model pθp\_{\\theta}under different conditioning. not converged Sample a minibatch ℬ⊂𝒮\\mathcal{B}\\subset\\mathcal{S}(x,y⋆)∈ℬ(x,y^{\\star})\\in\\mathcal{B}Sample on-policy response y^∼pS(⋅∣x)\\hat{y}\\sim p\_{S}(\\cdot\\mid x)Compute the token-wise divergence along the student rollout:

| ℓ(x,y⋆)←D(pT∥pS)(y^∣x)\=1\|y^|∑n\=1|y^|D(pT(⋅∣y^<n,x,y⋆)∥pS(⋅∣y^<n,x))\\ell(x,y^{\\star})\\leftarrow D\\big(p\_{T}\\,\\|\\,p\_{S}\\big)(\\hat{y}\\mid x)=\\frac{1}{|\\hat{y}|}\\sum\_{n=1}^{|\\hat{y}|}D\\!\\left(p\_{T}(\\cdot\\mid\\hat{y}\_{<n},x,y^{\\star})\\,\\big\\|\\,p\_{S}(\\cdot\\mid\\hat{y}\_{<n},x)\\right) |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |

Calculate loss ℒOPSD​(θ)←1|ℬ|​∑(x,y⋆)∈ℬℓ​(x,y⋆)\\mathcal{L}\_{\\mathrm{OPSD}}(\\theta)\\leftarrow\\frac{1}{|\\mathcal{B}|}\\sum\_{(x,y^{\\star})\\in\\mathcal{B}}\\ell(x,y^{\\star})and update θ\\theta 

\\Require

\\State

\\While

\\State

\\ForAll

\\State

\\State

\\EndFor

\\State

\\EndWhile

### 3.2 On-Policy Self-Distillation

##### Motivation: Learning by understanding solutions.

We propose a different perspective inspired by how students learn: when struggling with a problem, rather than extended trial-and-error, a student can examine the solution, understand the reasoning, and internalize the approach. Similarly, if a model has access to the correct answer or reasoning y⋆y^{\\star} and is sufficiently capable, it can rationalize the reasoning steps and teach itself—analogous to a student reviewing a solution and retracing why it works. This intuition motivates our framework: we exploit the ground-truth solution y⋆y^{\\star} directly as privileged information during training, enabling the model to serve as its own teacher without requiring external reward models or larger teacher models.

##### Teacher and student policies.

We instantiate two conditional distributions from the same language model pθp\_{\\theta} by varying the conditioning context. The _teacher policy_ conditions on privileged information—both the problem xx and the reference solution y⋆y^{\\star}:

| pT(⋅∣x,y⋆)≜pθ(⋅∣x,y⋆).p\_{T}(\\cdot\\mid x,y^{\\star})\\;\\triangleq\\;p\_{\\theta}(\\cdot\\mid x,y^{\\star}). |
| -------------------------------------------------------------------------------------------------------------- |

The _student policy_ observes only the problem statement, matching the inference-time condition:

| pS(⋅∣x)≜pθ(⋅∣x).p\_{S}(\\cdot\\mid x)\\;\\triangleq\\;p\_{\\theta}(\\cdot\\mid x). |
| ---------------------------------------------------------------------------------- |

Both policies share the same parameters θ\\theta but differ only in their conditioning context. To encourage the teacher to naturally evaluate the student’s generation, we add a prompt asking the teacher to generate a new solution after seeing the reference solution as shown in [Figure 2](#S3.F2 "In 3 Methods ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models"). However, the teacher doesn’t generate tokens, it only does rationalization implicitly through prefilling.

##### On-policy sampling from the student.

Given a problem xx, the student generates an on-policy response

| y^\=(y^1,…,y^\|y^|)∼pS(⋅∣x).\\hat{y}=(\\hat{y}\_{1},\\ldots,\\hat{y}\_{|\\hat{y}|})\\sim p\_{S}(\\cdot\\mid x). |
| --------------------------------------------------------------------------------------------------------------- |

Both policies then evaluate this student-generated trajectory. At each position nn, they induce_next-token_ distributions over yn∈𝒱y\_{n}\\in\\mathcal{V} conditioned on the same student prefix:

| pS​(yn∣x,y^<n),pT​(yn∣x,y⋆,y^<n),p\_{S}\\!\\left(y\_{n}\\mid x,\\hat{y}\_{<n}\\right),\\qquad p\_{T}\\!\\left(y\_{n}\\mid x,y^{\\star},\\hat{y}\_{<n}\\right), |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------- |

where y^<n≜(y^1,…,y^n−1)\\hat{y}\_{<n}\\triangleq(\\hat{y}\_{1},\\ldots,\\hat{y}\_{n-1}).

##### Training objective: Full-vocabulary logit distillation.

We instantiate a _full-vocabulary divergence objective_ that matches the teacher and student next-token distributions at each position. Given a student-generated sequence y^\\hat{y}, define the trajectory-averaged, token-wise divergence

| D​(pT∥pS)​(y^∣x)≜1\|y^|∑n\=1|y^|D(pT(⋅∣x,y⋆,y^<n)∥pS(⋅∣x,y^<n)),\\begin{split}D\\bigl(p\_{T}\\,\\|\\,p\_{S}\\bigr)(\\hat{y}\\mid x)&\\triangleq\\frac{1}{|\\hat{y}|}\\sum\_{n=1}^{|\\hat{y}|}D\\biggl(p\_{T}\\!\\left(\\cdot\\mid x,y^{\\star},\\hat{y}\_{<n}\\right)\\\\ &\\qquad\\big\\|\\;p\_{S}\\!\\left(\\cdot\\mid x,\\hat{y}\_{<n}\\right)\\biggr),\\end{split} | (6) |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --- |

where pS(⋅∣x,y^<n)p\_{S}(\\cdot\\mid x,\\hat{y}\_{<n}) and pT(⋅∣x,y⋆,y^<n)p\_{T}(\\cdot\\mid x,y^{\\star},\\hat{y}\_{<n}) denote distributions over the next token yn∈𝒱y\_{n}\\in\\mathcal{V}. Here, DD can be any distribution divergence measure such as the _generalized Jensen-Shannon divergence_ JSDβ\\operatorname{JSD}\_{\\beta}, defined for a weight β∈\[0,1\]\\beta\\in\[0,1\] as:

| JSDβ⁡(pT∥pS)\=β​DK​L​(pT∥m)+(1−β)​DK​L​(pS∥m)\\operatorname{JSD}\_{\\beta}(p\_{T}\\\|p\_{S})=\\beta D\_{KL}(p\_{T}\\|m)+(1-\\beta)D\_{KL}(p\_{S}\\|m) | (7) |
| ----------------------------------------------------------------------------------------------------------------------------------------------------- | --- |

where m\=β​pT+(1−β)​pSm=\\beta p\_{T}+(1-\\beta)p\_{S} is the interpolated mixture distribution. This full-vocabulary formulation provides dense, token-level feedback: the teacher, informed by y⋆y^{\\star}, exposes the student to the entire distribution over plausible next tokens and guides it toward reasoning paths that lead to the correct answer.

We minimize the expected divergence between teacher and student over on-policy student samples:

| ℒ​(θ)\=𝔼(x,y⋆)∼𝒮​\[𝔼y^∼pS(⋅∣x)​\[D​(pT∥pS)​(y^∣x)\]\].\\mathcal{L}(\\theta)=\\mathbb{E}\_{(x,y^{\\star})\\sim\\mathcal{S}}\\left\[\\mathbb{E}\_{\\hat{y}\\sim p\_{S}(\\cdot\\mid x)}\\left\[D\\bigl(p\_{T}\\,\\\|\\,p\_{S}\\bigr)(\\hat{y}\\mid x)\\right\]\\right\]. | (8) |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --- |

Gradients are backpropagated only through the student policy pSp\_{S}, while the teacher pTp\_{T} acts as a fixed full-distribution target conditioned on privileged information (x,y⋆)(x,y^{\\star}).

##### Per-Token Pointwise Divergence Clipping.

In our experiments, we observe that token-level divergence is highly skewed across vocabulary entries: a small subset of stylistic tokens exhibits much higher divergence than mathematically meaningful tokens (see Table [5](#A2.T5 "Table 5 ‣ Appendix B Experimental Details ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models")). This imbalance causes the training signal to be dominated by stylistic patterns. To address this, we apply pointwise clipping to the vocabulary-level divergence contributions. Let Df​(pT∥pS)D\_{f}(p\_{T}\\|p\_{S}) denote an ff\-divergence. At each token position nn and vocabulary entry vv, define:

| ℓn,v(f)\=pT​(v∣⋅)​f​(pS​(v∣⋅)pT​(v∣⋅)).\\ell\_{n,v}^{(f)}=p\_{T}(v\\mid\\cdot)\\;f\\!\\left(\\frac{p\_{S}(v\\mid\\cdot)}{p\_{T}(v\\mid\\cdot)}\\right). |
| ------------------------------------------------------------------------------------------------------------------------------------------------------- |

We compute the clipped divergence:

| Dclip(f)​(pT∥pS)\=1\|y^|​∑n\=1|y^|∑v∈𝒱min⁡(ℓn,v(f),τ).D\_{\\mathrm{clip}}^{(f)}(p\_{T}\\|p\_{S})=\\frac{1}{|\\hat{y}|}\\sum\_{n=1}^{|\\hat{y}|}\\sum\_{v\\in\\mathcal{V}}\\min(\\ell\_{n,v}^{(f)},\\tau). |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |

 

Figure 3: Token Efficiency of OPSD. We compare OPSD and GRPO on Qwen3-1.7B under the same effective training batch size, reporting Avg@12 accuracy with training steps and total tokens generated. Generation is capped at 1024 tokens for OPSD and 16k for GRPO. At the same number of training steps, OPSD uses significantly fewer tokens but outperforms GRPO on all benchmarks. Despite sampling more tokens, GRPO only receives a binary outcome reward, and stagnates due to reward diversity collapse (rightmost plot): more than half of its batches have zero reward standard deviation within 100 steps, yielding no gradient signal. OPSD sidesteps this disadvantage of outcome-based rewards by learning from a dense distillation loss even with fewer generated tokens.

Table 2: Performance comparison on mathematical reasoning benchmarks for Qwen3 models. We report Avg@12 under the sampling configuration recommended in the Qwen3 blog (temperature 1.01.0, maximum generation length 3838k); full details are provided in [Table 8](#A2.T8 "In Appendix B Experimental Details ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models"). For OPSD, we evaluate checkpoints every 20 steps up to 100 steps and report the best score. For GRPO, we report the peak performance within 500 training steps, though we find GRPO performance to decrease for some tasks due to entropy collapse in later steps. For SFT, we train on the same number of samples as OPSD. SFT performance degrades due to fine-tuning on concise reasoning solutions and reduces generation length at test time, whereas OPSD transforms them into dense learning signal through rationalization.

| Method          | AIME24 | AIME25 | HMMT25 | Average |
| --------------- | ------ | ------ | ------ | ------- |
| Qwen3-8B        |        |        |        |         |
| Base (Instruct) | 75.8   | 65.6   | 43.9   | 61.8    |
| \+ SFT          | 72.3   | 64.2   | 42.9   | 59.8    |
| \+ GRPO         | 76.4   | 68.9   | 46.7   | 64.0    |
| \+ OPSD         | 77.8   | 70.8   | 45.8   | 64.8    |
| Qwen3-4B        |        |        |        |         |
| Base (Instruct) | 74.9   | 66.4   | 42.2   | 61.2    |
| \+ SFT          | 70.2   | 62.3   | 43.4   | 58.6    |
| \+ GRPO         | 75.6   | 68.1   | 44.4   | 62.7    |
| \+ OPSD         | 76.4   | 68.3   | 46.1   | 63.6    |
| Qwen3-1.7B      |        |        |        |         |
| Base (Instruct) | 51.5   | 36.7   | 23.1   | 37.1    |
| \+ SFT          | 48.4   | 36.3   | 22.7   | 35.8    |
| \+ GRPO         | 51.1   | 38.3   | 23.7   | 37.7    |
| \+ OPSD         | 57.2   | 43.9   | 29.2   | 43.4    |

##### Alternative objective: Sampled-token distillation through policy gradient.

Following recent on-policy distillation methods (lu2025onpolicydistillation), we form a sampled-token reward signal (a reverse-KL signal on sampled actions) and optimize with policy gradient. For each position nn in a sampled sequence y^\\hat{y}, define the advantage term

| An​(x,y^)\=log⁡pT​(y^n∣x,y⋆,y^<n)−log⁡pS​(y^n∣x,y^<n),A\_{n}(x,\\hat{y})=\\log p\_{T}\\!\\left(\\hat{y}\_{n}\\mid x,y^{\\star},\\hat{y}\_{<n}\\right)-\\log p\_{S}\\!\\left(\\hat{y}\_{n}\\mid x,\\hat{y}\_{<n}\\right), |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |

and optimize the policy-gradient-style objective

| ℒ​(θ)\=−𝔼(x,y⋆)∼𝒮\[𝔼y^∼pS(⋅∣x)\[1\|y^|∑n\=1|y^|An(x,y^)×logpS(y^n∣x,y^<n)\]\].\\begin{split}\\mathcal{L}(\\theta)&=-\\mathbb{E}\_{(x,y^{\\star})\\sim\\mathcal{S}}\\biggl\[\\mathbb{E}\_{\\hat{y}\\sim p\_{S}(\\cdot\\mid x)}\\biggl\[\\frac{1}{|\\hat{y}|}\\sum\_{n=1}^{|\\hat{y}|}A\_{n}(x,\\hat{y})\\\\ &\\qquad\\times\\log p\_{S}\\!\\left(\\hat{y}\_{n}\\mid x,\\hat{y}\_{<n}\\right)\\biggr\]\\biggr\].\\end{split} | (9) |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --- |

An​(x,y^)A\_{n}(x,\\hat{y}) is treated as a constant with respect to θ\\theta (i.e., gradients do not flow through the advantage), so that gradients take the usual policy-gradient formAn​∇θlog⁡pSA\_{n}\\nabla\_{\\theta}\\log p\_{S}. Compared to the full-vocabulary divergence objective, this on-policy shaping objective operates only on sampled tokens, using the teacher’s log-probabilities to provide dense, trajectory-level shaping signals without explicitly matching the full distribution at each step.

##### OPSD as dense-reward policy gradient and comparison to STaR.

The objective in [Equation 9](#S3.E9 "In Alternative objective: Sampled-token distillation through policy gradient. ‣ 3.2 On-Policy Self-Distillation ‣ 3 Methods ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models") can be seen as policy gradient with dense, token-level rewards. In Appendix [Appendix D](#A4 "Appendix D Policy-Gradient Interpretation of OPSD and Comparison to STaR ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models"), we formalize this and contrast with STaR (zelikman2022star), a closely related method that also uses the same model to generate reasoning traces, then performs rejection sampling followed by SFT on correct traces. This procedure can be viewed as policy gradient with a sequence-level binary reward that assigns identical credit to all tokens and vanishes when samples are incorrect. In contrast, OPSD provides feedback at every token position regardless of final-answer correctness.

## 4 Experiments

We conduct comprehensive experiments to answer the following research questions:

* (1)  
How does OPSD compare to SFT and GRPO in reasoning performance and sample efficiency? (§[4.2](#S4.SS2 "4.2 Main Results ‣ 4 Experiments ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models"))
* (2)  
How does per-token pointwise KL clipping in OPSD help stabilizing training? (§[4.3.3](#S4.SS3.SSS3 "4.3.3 Effect of Per-Token Pointwise Clipping ‣ 4.3 Ablation Studies & Discussions ‣ 4 Experiments ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models"))
* (3)  
What is the effect of generation style, generation length on performance? (§[4.3.4](#S4.SS3.SSS4 "4.3.4 Effect of Generation Length ‣ 4.3 Ablation Studies & Discussions ‣ 4 Experiments ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models"))
* (4)  
Does full-vocabulary logit distillation provide benefits over sampled-token policy gradient? (§[4.3.5](#S4.SS3.SSS5 "4.3.5 Learning Objective Comparison: Full Vocabulary Logits Distillation vs. Sampled-Token Distillation ‣ 4.3 Ablation Studies & Discussions ‣ 4 Experiments ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models"))

### 4.1 Experimental Setup

Models and datasets. We experiment with the Qwen3 (qwen3technicalreport) model family at three scales: Qwen3-1.7B, Qwen3-4B, and Qwen3-8B, using the instruct-tuned versions. For training data, we use the mathematical reasoning subset of OpenThoughts (guha2025openthoughtsdatarecipesreasoning), sampling up to 30K problem-solution pairs with chain-of-thought reasoning. We evaluate on competition-level mathematics benchmarks including AIME 2024, AIME 2025, HMMT 2025.

Baselines. We compare against two methods trained on the same dataset: (1) SFT, standard supervised fine-tuning on expert trajectories, which can be seen as off-policy distillation from a more powerful LLM that generated the reasoning traces; (2) GRPO (shao2024deepseekmath), group relative policy optimization with binary outcome rewards verified against ground-truth answers. The max generation length is set to 16k.

Implementation details. We fix the teacher policy to be the initial policy, rather than the currently updating learning policy, as we find this helps stabilize training and implicitly acts as regularization to prevent excessive deviation from the initial policy. We use full-vocabulary logit distillation in our experiments. All experiments are conducted on A100 or H100 GPUs with LoRA (hu2022lora). More experimental details are in Appendix [B](#A2 "Appendix B Experimental Details ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models").

### 4.2 Main Results

Table [2](#S3.T2 "Table 2 ‣ Per-Token Pointwise Divergence Clipping. ‣ 3.2 On-Policy Self-Distillation ‣ 3 Methods ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models") reports results on competition-level mathematical reasoning benchmarks. OPSD consistently outperforms SFT and improves over the base model across all scales, matching or exceeding GRPO in every setting. Notably, OPSD achieves these gains using only a single rollout per problem and converges within 100 steps, with each problem requiring only 1024 sampled tokens, whereas GRPO requires 8 rollouts of 16k tokens each and may exhibit performance degradation in later steps due to entropy collapse—with most of reward standard deviations within a group being zero under this OpenThoughts dataset, yielding no learning signal and wasting sampling budget. We also observe consistent performance degradation under SFT across tasks and model scales when trained on the same dataset, which we attribute to the concise reasoning style of the ground truth solutions which has reduced reasoning lengths at test time. We attribute OPSD’s token efficiency to dense token-level supervision from the teacher distribution, and we hypothesize that earlier tokens may contribute more to effective distillation as they could represent more critical branching points in the reasoning process.

As shown in [Figure 3](#S3.F3 "In Per-Token Pointwise Divergence Clipping. ‣ 3.2 On-Policy Self-Distillation ‣ 3 Methods ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models"), OPSD achieves higher token learning efficiency within 100 steps of training as compared to GRPO. Within 100 steps, GRPO’s performance stagnates with less learning signal when the outcome reward within as sampling group remains the same, leading to zero gradient. These results suggest that OPSD may extract learning signal from the same reasoning datasets more efficiently than both GRPO and SFT, while substantially reducing training time.

### 4.3 Ablation Studies & Discussions

In this section, we conduct extensive ablations to study key design choices in OPSD, including (1) the divergence objective, (2) the generation styles of the student and teacher (e.g., thinking-mode on/off), (3) the effect of per-token KL clipping, (4) the impact of student generation length, and (5) comparison between full-vocabulary logit distillation with sampled-token distillation.

#### 4.3.1 Effect of Divergence Objective

A key design choice in OPSD is the divergence used for per-token distribution matching between the privileged teacher and the student. We compare forward KL, reverse KL, and JSD on AIME25 with Qwen3-1.7B in [Table 3](#S4.T3 "In 4.3.1 Effect of Divergence Objective ‣ 4.3 Ablation Studies & Discussions ‣ 4 Experiments ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models"). All objectives are evaluated under the same pointwise clipping scheme for stability. Forward KL consistently yields the strongest gains, improving performance from 36.7 to 43.9 at step 50 and remaining above the baseline at step 100\. In contrast, reverse KL and JSD provide limited or negative improvements. We therefore adopt forward KL in all remaining experiments.

Table 3: Comparison of divergence objectives on AIME25 with Qwen3-1.7B. We report Avg@12 at different training steps. Forward KL significantly improves performance over the base model, while reverse KL and JSD (β\=0.5\\beta=0.5) show limited or negative gains.

| Method                                                       | Base | Step 50 | Step 100 |
| ------------------------------------------------------------ | ---- | ------- | -------- |
| Forward KL (KL​(pT∥pS)\\mathrm{KL}(p\_{T}\\parallel p\_{S})) | 36.7 | 43.9    | 41.1     |
| Reverse KL (KL​(pS∥pT)\\mathrm{KL}(p\_{S}\\parallel p\_{T})) | 36.7 | 37.5    | 35.0     |
| JSD (β\=0.5\\beta=0.5)                                       | 36.7 | 36.9    | 39.0     |

#### 4.3.2 Effect of Generation Styles and per-token KL Clipping

Another key design choice in OPSD is the generation style of the student and teacher models, as it determines both which tokens the student learns from and the style of supervision provided by the teacher. Qwen3 models support two generation modes: Thinking Mode on (TM-on), in which the model produces self-reflective chain-of-thought tokens, and Thinking Mode off (TM-off), in which it generates responses directly. To determine which combination yields the most effective learning signal, we analyze the forward KL divergence KL​(pT∥pS)\\mathrm{KL}(p\_{T}\\|p\_{S}) across all four student/teacher mode pairings, categorizing tokens into three groups: math (numerals, operators, and mathematical keywords), style (reasoning connectives), and other. Table [5](#A2.T5 "Table 5 ‣ Appendix B Experimental Details ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models") reports the mean per-token KL within each category.

Across all model sizes, the TM-off student paired with a TM-on teacher yields the largest KL on math tokens, indicating stronger supervision on mathematically relevant tokens. The reported KL values correspond to the expected divergence over the vocabulary at each position; as shown in Table [5](#A2.T5 "Table 5 ‣ Appendix B Experimental Details ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models"), this expectation is highly skewed, with stylistic tokens contributing disproportionately large values. This motivates our use of pointwise clipping to control such heavy-tailed contributions. Empirically, this configuration achieves the best downstream performance. We therefore adopt the TM-off student / TM-on teacher configuration.

 

Figure 4: Effect of Per-Token pointwise KL Clipping on Qwen3-1.7B evaluated on AIME24\. Clipping prevents performance collapse.

#### 4.3.3 Effect of Per-Token Pointwise Clipping

As shown in [Table 5](#A2.T5 "In Appendix B Experimental Details ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models"), stylistic tokens can exhibit higher KL divergence than math-related tokens, causing them to dominate the training signal. We mitigate this issue using per-token pointwise clipping. As shown in Figure [4](#S4.F4 "Figure 4 ‣ 4.3.2 Effect of Generation Styles and per-token KL Clipping ‣ 4.3 Ablation Studies & Discussions ‣ 4 Experiments ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models") for Qwen3-1.7B, clipping stabilizes training and prevents performance degradation, which is particularly important given that OPSD converges rapidly within a hundred steps of training.

#### 4.3.4 Effect of Generation Length

 

Figure 5: Effect of Generation Length on Qwen3-1.7B. We compare student generation length of 1024 vs 4096 on AIME25 and AIME24.

Since our objective operates at the token level (Eq. [6](#S3.E6 "Equation 6 ‣ Training objective: Full-vocabulary logit distillation. ‣ 3.2 On-Policy Self-Distillation ‣ 3 Methods ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models")), the number of generated tokens per sample directly determines the amount of supervision signal available to the student. Longer sequences expose the student to more teacher feedback, but they also increase computational cost and may introduce noisy or uninformative continuations. To study this trade-off, we conduct an ablation on Qwen3-1.7B by varying the generation length of on-policy sampled student responses among 1024 and 4096 tokens and use full-vocabulary logit distillation. As shown in Figure [5](#S4.F5 "Figure 5 ‣ 4.3.4 Effect of Generation Length ‣ 4.3 Ablation Studies & Discussions ‣ 4 Experiments ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models"), increasing the generation length does not lead to consistent improvements across either task. We attribute this to early tokens being more critical for learning: as the student generation grows longer, later tokens become increasingly predictable to the teacher when conditioned on a sufficiently long student prefix so less penalties are applied to later tokens. This phenomenon is also noted in (lu2025onpolicydistillation).

#### 4.3.5 Learning Objective Comparison: Full Vocabulary Logits Distillation vs. Sampled-Token Distillation

Table 4: Ablation on divergence computation strategies for OPSD on Qwen3\-4B with 2048 generation length for distillation. We report pass@8 accuracy on AIME25 and HMMT25\. Full-distribution objectives (logit distillation) outperform sampled-token objectives.

| Method Variant                                                  | AIME25 | HMMT25 |
| --------------------------------------------------------------- | ------ | ------ |
| OPSD w/ Full-vocabulary logit distillation (agarwal2024policy)  | 84.1   | 60.0   |
| OPSD w/ Sampled-token distillation (lu2025onpolicydistillation) | 82.1   | 57.3   |

Our objective in Eq. [6](#S3.E6 "Equation 6 ‣ Training objective: Full-vocabulary logit distillation. ‣ 3.2 On-Policy Self-Distillation ‣ 3 Methods ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models") is defined as a per-token discrepancy between the teacher and student _distributions_. In practice, OPSD can instantiate this objective in two ways. (1) Full-vocabulary logit distillation (as in GKD (agarwal2024policy)): for each token position, we compute D​(pT∥pS)D(p\_{T}\\,\\|\\,p\_{S}) over the entire vocabulary via a full softmax, yielding a proper token-level ff\-divergence between the two policies. (2) Sampled-token advantage policy-gradient objective (as in the on-policy distillation method of lu2025onpolicydistillation): we evaluate teacher and student log-probabilities only at the token actually sampled by the student, y^n\\hat{y}\_{n}, and use the reverse-KL term as a scalar advantage inside a policy-gradient-style loss. Thus, the first variant directly matches full token distributions, whereas the second optimizes an on-policy RL objective shaped by the teacher’s log-probabilities rather than a full-distribution divergence. We compare these variants on Qwen3-4B using a 2048-token generation budget during distillation. Table [4](#S4.T4 "Table 4 ‣ 4.3.5 Learning Objective Comparison: Full Vocabulary Logits Distillation vs. Sampled-Token Distillation ‣ 4.3 Ablation Studies & Discussions ‣ 4 Experiments ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models") summarizes the results. The full-vocabulary divergence objective provides a consistent gain over the sampled-token objective. This suggests that exposing the student to the full teacher distribution offers richer supervision than relying solely on per-token on-policy shaping. However, the full-vocabulary computation incurs higher peak memory usage due to storing vocabulary-sized logits at every position, indicating a trade-off between performance and efficiency.

## 5 Related Work

##### LLM Self-Training.

Our work connects to a line of research showing that LLMs can improve by generating and exploiting their own supervision signals (allentowards; xu2024survey; chen2024self; wang2023self; sun2023principle; yuan2024self; yang2024self). Closest in spirit is _context distillation_ (snell2022learning), which uses the same underlying model as both teacher and student by providing the teacher with privileged context and then SFT the student on the teacher’s _generated_ outputs without context. This can be viewed as _off-policy_, where the learning signal is a discrete token sequence. In the reasoning domain, ReST (gulcehre2023reinforced) and STaR (zelikman2022star) similarly rely on iterative self-training loops—generate rationales conditioned on hints or answers, filter by rewards or ground-truth answers, and fine-tune on successful trajectories—again yielding hard distillation; mitra2025semantic extends this to soft distillation. In-context editing (qicontext) does on-policy sample from student and shows that _context-induced_ knowledge can be internalized via soft distillation by minimizing divergences and demonstrates this in knowledge editing settings. OPSD differs from these approaches in that we perform _on-policy, soft distillation_ on the student’s own rollouts for reasoning tasks: the teacher’s supervision is per-token distribution matching rather than generating a rationale for SFT. OPSD frames reasoning improvement as learning a conditional distribution induced jointly by the dataset’s ground-truth solutions and the model’s own reasoning ability. Concurrently, SDPO (hubotter2026reinforcement) explored similar algorithm with environment feedbacks as privilledged information and SDFT (shenfeld2026selfdistillationenablescontinuallearning) explored on-policy self-distillation on continual learning tasks.

On-Policy Distillation methods train a student model directly on trajectories sampled from its own policy, while a teacher model provides per-token guidance through KL-based regularization or related objectives (agarwal2024policy; xuspeculative; gu2024minillm; lu2025onpolicydistillation; xiao2026mimov2flashtechnicalreport; qwen3). These approaches mitigate distribution shift by optimizing directly on the student’s visitation distribution, but they typically rely on a distinct and often larger teacher model. In this work, we explore whether an LLM can teach itself by conditioning on more privileged answer information and leveraging its own reasoning capability to guide a weaker version of itself toward improved reasoning. On-policy training paradigms are also widely used in robotics and deep reinforcement learning, such as DAgger (ross2011reduction), where a human teacher provides corrective supervision on the states visited by the student policy.

Improving LLM Reasoning through SFT and RL.SFT and RL are two primary methods for improving LLM reasoning ability. SFT on high-quality reasoning traces has demonstrated strong performance (yu2023metamath; numina\_math\_datasets; pasteropenwebmath; openthoughts; ye2025limoreasoning; muennighoff2025s1; zhou2023lima). However, prior work shows that SFT can rely on memorization rather than robust generalization (chu2025sft). In contrast, RL optimizes directly for outcome-based objectives can exhibit better generalization (huan2025does). More recent algorithms such as GRPO (guo2025deepseek; shao2024deepseekmath) enable scalable RL by estimating advantages from group-level rewards without requiring an explicit critic as in PPO (schulman2017proximal). Building on this line of work, a growing body of research highlights the effectiveness of RLVR for reasoning tasks (yu2025dapo; liu2025understanding; yue2025vapo; Polaris2025; zheng2025group).

## 6 Conclusion

We introduced On-Policy Self-Distillation (OPSD), a simple yet effective framework for post-training large language models on reasoning tasks. The intuition behind OPSD is that a sufficiently capable reasoning LLM can teach itself when it has access to privileged information about the answer to a reasoning problem, utilizing its own rationalization ability to grade its weaker self without access to the ground truth. We experimentally demonstrated that OPSD achieves better performance than off-policy distillation/SFT, and performs on par with or better than GRPO, while exhibiting significantly better sample efficiency than GRPO.

## 7 Impact Statement

This paper presents work whose goal is to advance the field of machine learning. Our method improves the efficiency of training language models for reasoning tasks, reducing computational costs compared to existing reinforcement learning approaches. We do not foresee specific negative societal consequences.

## References

## Appendix A Limitations and Future Directions

Due to computational constraints, our experiments are limited to models up to 8B parameters. It remains an open question whether this trend continues at scales beyond 8B parameters. Several promising directions warrant further investigation. First, our current framework does not explicitly leverage correctness verification of generated answers; incorporating such signals could provide additional learning objectives beyond distribution matching. Finally, problem difficulty plays a crucial role in self-distillation: if reasoning problems exceed the model’s comprehension threshold, the teacher policy cannot provide meaningful supervision even with access to ground-truth solutions. This suggests that curriculum learning strategies—gradually increasing problem difficulty as the model improves—could enhance training effectiveness. Exploring adaptive curricula that maintain problems at the frontier of model capabilities represents an important direction for scaling OPSD to more challenging reasoning tasks.

## Appendix B Experimental Details

Table 5: Per-token KL divergence by token category across generation styles.Mean per-token KL divergence broken down by token category (see Appendix [C](#A3 "Appendix C Token Category Definitions ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models") for detailed definitions), averaged over 10 problems. Thinking Mode off/on indicates whether the student or teacher LLM’s prompt format enables thinking mode. We find when student’s generation’s thinking mode is off and when the teacher’s thinking mode is on, the KL signal on math related tokens are the highest. And we choose this setup for our experiments.

| Qwen3-1.7B | Qwen3-4B | Qwen3-8B |      |       |       |      |       |       |      |       |
| ---------- | -------- | -------- | ---- | ----- | ----- | ---- | ----- | ----- | ---- | ----- |
| Student    | Teacher  | Style    | Math | Other | Style | Math | Other | Style | Math | Other |
| TM-off     | TM-off   | 0.68     | 0.12 | 0.11  | 0.61  | 0.06 | 0.10  | 0.56  | 0.05 | 0.11  |
| TM-on      | TM-off   | 0.51     | 0.10 | 0.17  | 0.41  | 0.05 | 0.18  | 0.33  | 0.05 | 0.15  |
| TM-on      | TM-on    | 0.51     | 0.09 | 0.08  | 0.50  | 0.04 | 0.09  | 0.42  | 0.04 | 0.08  |
| TM-off     | TM-on    | 0.85     | 0.14 | 0.25  | 0.92  | 0.10 | 0.29  | 0.79  | 0.06 | 0.25  |

We provide the training and evaluation configurations for our SFT, GRPO and OPSD experiments in Tables [7](#A2.T7 "Table 7 ‣ Appendix B Experimental Details ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models"), [6](#A2.T6 "Table 6 ‣ Appendix B Experimental Details ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models") and [8](#A2.T8 "Table 8 ‣ Appendix B Experimental Details ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models"). Note that we adopt the Thinking-Mode-off student / Thinking-Mode-on teacher configuration for main OPSD experiments. For more experiment details, please refer to our released training code in <https://github.com/siyan-zhao/OPSD>.We didn’t conduct tuning for the clipping parameter τ\\tau, optimizing this hyperparameter may yield further performance gains within the same 100-step budget for larger models.

Table 6: Training Configuration for GRPO and OPSD

| Parameter                        | GRPO                                | OPSD                   |
| -------------------------------- | ----------------------------------- | ---------------------- |
| Learning Rate                    | 5×10−65\\times 10^{-6}              | 5×10−65\\times 10^{-6} |
| Effective Batch Size             | 32                                  | 32                     |
| LoRA Rank (rr)                   | 64                                  | 64                     |
| LoRA Alpha (α\\alpha)            | 128                                 | 128                    |
| LoRA Target Modules              | q\_proj, k\_proj, v\_proj, o\_proj, |                        |
| gate\_proj, up\_proj, down\_proj |                                     |                        |
| Max Completion Length            | 16,000                              | 1024                   |
| Number of Generations per Prompt | 8                                   | 1                      |
| Sampling Temperature             | 1.2                                 | 1.1                    |
| KL Coefficient (β\\beta)         | 0.0                                 | –                      |
| Training Steps                   | 500                                 | 100                    |

Table 7: Training Configuration for SFT.

| Parameter                        | SFT                                 |
| -------------------------------- | ----------------------------------- |
| Learning Rate                    | 5×10−65\\times 10^{-6}              |
| Effective Batch Size             | 32                                  |
| LoRA Rank (rr)                   | 64                                  |
| LoRA Alpha (α\\alpha)            | 128                                 |
| LoRA Target Modules              | q\_proj, k\_proj, v\_proj, o\_proj, |
| gate\_proj, up\_proj, down\_proj |                                     |
| Max Sequence Length              | 16000                               |
| Number of Training Step          | 100                                 |

Table 8: Evaluation Parameters.

| Parameter          | Value   |
| ------------------ | ------- |
| Max New Tokens     | 38912   |
| Thinking Mode      | Enabled |
| Top-p              | 0.95    |
| Top-k              | \-1     |
| Min-p              | 0.0     |
| Presence Penalty   | 0.0     |
| Samples per Prompt | 12      |
| Temperature        | 1.0     |

All experiments were conducted using 8 A100 or H100 GPUs with gradient checkpointing and Flash Attention 2 for memory efficiency. We use the AdamW (loshchilov2017decoupled) optimizer and bfloat16 precision for all training runs. For OPSD, unless otherwise stated, we used full-vocabulary logit distillation.

## Appendix C Token Category Definitions

We categorize tokens into style and math groups using predefined keyword lists. These keyword sets are used to analyze the per-token KL divergence stylistic tokens and mathematical knowledge tokens as in [Section 4.3.1](#S4.SS3.SSS1 "4.3.1 Effect of Divergence Objective ‣ 4.3 Ablation Studies & Discussions ‣ 4 Experiments ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models").

##### Style Tokens.

maybe, perhaps, probably, possibly, let, okay, ok, alright, hmm, wait, because, since, so, thus, hence, therefore, but, however, although, though, yet, or, alternatively, instead, otherwise, actually, really, just, simply, basically, very, quite, pretty, rather, fairly, now, then, next, first, second, finally, try, see, check, note, recall, think, idea, strategy, approach, method, way, would, could, should, might, can, huge, large, big, small, tiny, interesting, tricky, complex, simple.

##### Math Tokens.

exponential, exponent, power, powers, base, logarithm, logarithms, log, ln, compare, comparing, comparison, less, equal, larger, smaller, greater, factor, factors, prime, divisible, equation, expression, formula, inequality, rational, irrational, real, integer, coefficient, variable, constant, sum, product, difference, quotient, fraction, denominator, numerator, root, square, cube, nth, maximum, minimum, optimize, bound.

## Appendix D Policy-Gradient Interpretation of OPSD and Comparison to STaR

Our OPSD objective in [Equation 9](#S3.E9 "In Alternative objective: Sampled-token distillation through policy gradient. ‣ 3.2 On-Policy Self-Distillation ‣ 3 Methods ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models") can be interpreted as a policy-gradient update with a _dense, token-level_ reward signal derived from privileged information. In this section, we show: (1) OPSD can be seen as a dense-reward policy gradient, and (2) we contrast OPSD with STaR, demonstrating that STaR’s learning signal is _sequence-level_ while OPSD is _token-level_.

### D.1 STaR as Sequence-Level Policy-Gradient

STaR (zelikman2022star) can be viewed as an approximation to an RL-style policy gradient objective. The language model pθp\_{\\theta} induces a joint distribution over rationale rr and answer yy:

| pθ​(r,y∣x)\=pθ​(r∣x)​pθ​(y∣x,r),p\_{\\theta}(r,y\\mid x)=p\_{\\theta}(r\\mid x)\\,p\_{\\theta}(y\\mid x,r), |
| ----------------------------------------------------------------------------------------------------------- |

where the model first samples a latent rationale rr before predicting the final answer yy. Given an indicator reward R​(y)\=𝟏​(y\=y⋆)R(y)=\\mathbf{1}(y=y^{\\star}), the expected return across the dataset 𝒮\={(xi,yi⋆)}i\=1N\\mathcal{S}=\\{(x\_{i},y\_{i}^{\\star})\\}\_{i=1}^{N} is

| JSTaR​(θ)\=∑i\=1N𝔼(r,y)∼pθ(⋅∣xi)​\[𝟏​(y\=yi⋆)\].J\_{\\text{STaR}}(\\theta)=\\sum\_{i=1}^{N}\\mathbb{E}\_{(r,y)\\sim p\_{\\theta}(\\cdot\\mid x\_{i})}\\big\[\\mathbf{1}(y=y\_{i}^{\\star})\\big\]. | (10) |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---- |

Applying the log-derivative trick yields a policy gradient:

| ∇θJSTaR​(θ)\=∑i\=1N𝔼(r,y)∼pθ(⋅∣xi)​\[𝟏​(y\=yi⋆)​∇θlog⁡pθ​(r,y∣xi)\].\\nabla\_{\\theta}J\_{\\text{STaR}}(\\theta)=\\sum\_{i=1}^{N}\\mathbb{E}\_{(r,y)\\sim p\_{\\theta}(\\cdot\\mid x\_{i})}\\Big\[\\mathbf{1}(y=y\_{i}^{\\star})\\,\\nabla\_{\\theta}\\log p\_{\\theta}(r,y\\mid x\_{i})\\Big\]. | (11) |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---- |

Note that the indicator function discards the gradient for all sampled rationales that do not lead to the correct answer yi⋆y\_{i}^{\\star}: this corresponds to the filtering step in STaR.

One limitation is that STaR’s reward is _sequence-level_: the binary indicator 𝟏​(y\=y⋆)\\mathbf{1}(y=y^{\\star}) provides the same signal to all tokens in a trajectory, offering no intermediate credit assignment. When all sampled trajectories are all incorrect, the learning signal vanishes.

### D.2 OPSD as Dense-Reward Policy Gradient

The sampled-token objective in [Equation 9](#S3.E9 "In Alternative objective: Sampled-token distillation through policy gradient. ‣ 3.2 On-Policy Self-Distillation ‣ 3 Methods ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models") can also be viewed as a policy-gradient method, but with a token-level reward. Fix a training pair (x,y⋆)(x,y^{\\star}) and let the student generate a trajectory y^∼pS(⋅∣x)\\hat{y}\\sim p\_{S}(\\cdot\\mid x). At each position nn, define the per-token reward:

| rn​(x,y^)≜log⁡pT​(y^n∣x,y⋆,y^<n)−log⁡pS​(y^n∣x,y^<n).r\_{n}(x,\\hat{y})\\triangleq\\log p\_{T}(\\hat{y}\_{n}\\mid x,y^{\\star},\\hat{y}\_{<n})-\\log p\_{S}(\\hat{y}\_{n}\\mid x,\\hat{y}\_{<n}). |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |

This reward measures how much the privileged teacher prefers the sampled token y^n\\hat{y}\_{n} relative to the student. As stated in the main text, we treat rnr\_{n} (equivalently, the advantage AnA\_{n}) as a constant with respect to θ\\theta when computing gradients—that is, we stop gradients through both pTp\_{T} and pSp\_{S} in the reward computation. Under this treatment, the gradient of [Equation 9](#S3.E9 "In Alternative objective: Sampled-token distillation through policy gradient. ‣ 3.2 On-Policy Self-Distillation ‣ 3 Methods ‣ Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models") takes the standard policy-gradient form:

| ∇θℒ​(θ)\=−𝔼(x,y⋆)∼𝒮​\[𝔼y^∼pS(⋅∣x)​\[1\|y^|​∑n\=1|y^|rn​(x,y^)​∇θlog⁡pS​(y^n∣x,y^<n)\]\],\\nabla\_{\\theta}\\mathcal{L}(\\theta)=-\\mathbb{E}\_{(x,y^{\\star})\\sim\\mathcal{S}}\\left\[\\mathbb{E}\_{\\hat{y}\\sim p\_{S}(\\cdot\\mid x)}\\left\[\\frac{1}{|\\hat{y}|}\\sum\_{n=1}^{|\\hat{y}|}r\_{n}(x,\\hat{y})\\,\\nabla\_{\\theta}\\log p\_{S}(\\hat{y}\_{n}\\mid x,\\hat{y}\_{<n})\\right\]\\right\], |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |

which corresponds to maximizing the expected per-token reward along on-policy student rollouts:

| JO​P​S​D​(θ)\=𝔼(x,y⋆)∼𝒮​\[𝔼y^∼pS(⋅∣x)​\[1\|y^|​∑n\=1|y^|rn​(x,y^)\]\].J\_{OPSD{}}(\\theta)=\\mathbb{E}\_{(x,y^{\\star})\\sim\\mathcal{S}}\\left\[\\mathbb{E}\_{\\hat{y}\\sim p\_{S}(\\cdot\\mid x)}\\left\[\\frac{1}{|\\hat{y}|}\\sum\_{n=1}^{|\\hat{y}|}r\_{n}(x,\\hat{y})\\right\]\\right\]. |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |

This reward is dense: it provides a learning signal at every token position, regardless of whether the final answer is correct.

##### Comparison.

Both STaR and OPSD can be understood as policy-gradient methods, but their reward structures differ fundamentally. STaR uses a sequence-level indicator 𝟏​(y\=y⋆)\\mathbf{1}(y=y^{\\star}) that assigns the same signal to all tokens; when all sampled trajectories are incorrect, the learning signal vanishes entirely. In contrast, OPSD provides a token-level reward rnr\_{n} at every position, enabling fine-grained credit assignment even when the final answer is wrong.

BETA

[ ](javascript:toggleReadingMode%28%29; "Disable reading mode, show header and footer") 