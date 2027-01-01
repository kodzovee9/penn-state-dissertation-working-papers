---
title: "Who Can Afford to Verify? Credit Constraints and the Observed Returns to AI"
author: "Kodzovi Senu Abalo"
date: "Preliminary draft, January 2027"
abstract: |
  Artificial intelligence makes advice cheap but not reliable, and checking it costs money and skill. I study users who may ignore AI advice, use it unchecked, or pay upfront to check it. Three results follow. First, the cost of being unable to finance checking is tent-shaped in AI reliability: it is largest for moderately reliable AI and vanishes when AI is either poor or excellent. Second, the observed gap between adopters and non-adopters mixes the causal effect with selection on ability and liquidity, so expanding credit can raise welfare while lowering the observed return. Third, overconfidence in AI, combined with costly checking, can produce a near-zero average effect that conceals gains for high-ability users and losses for low-ability users. The model yields an experimental design that separates credit, beliefs, and the cost of checking. Numerical results are illustrative and not calibrated.
---

# 1. Introduction

In a five-month field experiment with 640 Kenyan entrepreneurs, access to a GPT-4 business mentor had no detectable average effect, but high performers gained and low performers lost (Otis et al., 2023). Why would free advice harm those who most need it?

This paper proposes that the scarce input is not advice but the means to check it. Checking requires skill and an upfront outlay, such as an expert's time, a small trial, or a laboratory test. Poor users may therefore face a choice that richer users do not: act on unverified advice or forgo it.

**Relation to the literature.** Catalini, Hui, and Wu (2026) argue that human verification, not intelligence, is the binding constraint on growth. Huang, Xiao, and Vishnoi (2026) model a rational worker who chooses delegation and verification, and show that small differences in verification ability cause sharp changes in behavior. Gan and Gan (2026) study how automated checks erode human expertise. The regimes in Section 3 are close to this work and are not claimed as new. The intended contribution is to add an upfront financing constraint and to derive its consequences for *measured* returns to AI. The analysis parallels Abalo (2026), where ability and credit constraints distort the observed returns to child work.

# 2. Model

A user receives AI advice that is correct with probability $p$. Acting on correct advice yields $b>0$; acting on incorrect advice costs $L>0$. Checking costs $c$, paid upfront, and detects incorrect advice with probability $q\in(0,1)$. Detected errors are discarded at no further loss, and correct advice is never rejected. Users are risk neutral and choose among:

- abstaining, with payoff $0$;
- unchecked use, with payoff $U(p)=pb-(1-p)L$;
- checked use, with payoff $V(p)=pb-(1-p)(1-q)L-c$.

Users differ in ability $a$, liquid wealth $A$, and stakes $L$. Ability lowers the cost of checking, $c(a)=c_0a^{-\eta}$. Checking is feasible only if
$$c(a)\le A+\bar d,$$
where $\bar d$ is a borrowing limit at a zero interest rate. Users act on a believed reliability $\hat p=p+\omega$. Beliefs are accurate when $\omega=0$, which is assumed until Section 5.

# 3. Who checks, and who cannot

Define
$$p_V=\frac{(1-q)L+c}{b+(1-q)L},\qquad p_U=\frac{L}{b+L},\qquad p^*=1-\frac{c}{qL},\qquad \bar c=\frac{qLb}{b+L}.$$

**Proposition 1 (Regimes).** Suppose checking is affordable. If $c<\bar c$, then $p_V<p_U<p^*$, and the user abstains for $p<p_V$, checks for $p\in(p_V,p^*)$, and uses advice unchecked for $p>p^*$. If $c\ge\bar c$, the user never strictly prefers checking. At $p^*$ the undetected error rate jumps from $(1-p^*)(1-q)$ to $1-p^*$. Private surplus is nonetheless continuous and nondecreasing in $p$.

*Proof.* $V-U=(1-p)qL-c$ is decreasing in $p$ and zero at $p^*$. $U$ and $V$ are increasing, with zeros at $p_U$ and $p_V$. Since $V(p_U)=\bar c-c$, we have $V(p_U)>0$ if and only if $c<\bar c$, which gives $p_V<p_U<p^*$. If $c\ge\bar c$, then $V\le U$ whenever $U\ge0$, and $V\le0$ whenever $U\le0$. Private surplus is the maximum of nondecreasing continuous functions. $\square$

Better AI can thus raise undetected errors without harming an informed user. It lowers social surplus only if errors also harm others: with third-party damage $\xi$ per undetected error, social surplus falls at $p^*$ by $\xi q(1-p^*)$.

![Figure 1. Regimes for a representative user ($b=1$, $L=1.5$, $q=0.8$, $c=0.2$). Social surplus also falls at $p_V$, where use begins.](regimes.png){width=6.3in}

**Proposition 2 (Cost of the constraint).** Let $c<\bar c$. For a user who cannot finance checking, the surplus loss is
$$\Lambda(p)=\begin{cases}0 & p<p_V\\ V(p) & p_V\le p<p_U\\ (1-p)qL-c & p_U\le p<p^*\\ 0 & p\ge p^*.\end{cases}$$
It peaks at $p_U$, where it equals $\bar c-c$.

*Proof.* The constrained user obtains $\max\{U,0\}$ and the unconstrained user $\max\{U,V,0\}$. Apply Proposition 1. $\square$

The constraint changes character with reliability. Below $p_U$ it excludes: the user forgoes AI. Above $p_U$ it exposes: the user acts unchecked. In this model, sufficiently reliable AI removes the private cost of the constraint. This is a static shortfall rather than a poverty trap, which would require wealth dynamics.

![Figure 2. Surplus loss from being unable to finance checking.](constraint_cost.png){width=4.2in}

# 4. Observed returns

Without AI, income is $y_0$, which rises with ability and wealth. Let $D$ indicate use and $\tau$ its expected net effect. The gap between users and non-users is
$$\Delta=\underbrace{E[\tau\mid D=1]}_{\text{causal effect on adopters}}+\underbrace{E[y_0\mid D=1]-E[y_0\mid D=0]}_{\text{selection}}.$$

**Proposition 3 (Credit and the observed gap).** With accurate beliefs, a higher $\bar d$ weakly raises every user's surplus. Its effect on $\Delta$ is ambiguous. Let $N_1,N_0$ be the population shares of users and non-users, and $\bar Y_1,\bar Y_0$ their mean incomes. If a small mass $\varepsilon$ enters with mean baseline income $m$ and mean effect $t$, and existing users who switch to checking gain $G$ in total, then to first order
$$d\Delta=\varepsilon\left[\frac{m+t-\bar Y_1}{N_1}+\frac{m-\bar Y_0}{N_0}\right]+\frac{G}{N_1}.$$

*Proof.* A higher $\bar d$ enlarges the choice set, so surplus cannot fall. The expression follows from differentiating the two group means. $\square$

Entrants who earn less than existing users pull the gap down; entrants who earn more than remaining non-users push it up. The observed gap is therefore not a reliable guide to whether credit helped.

**Simulation.** I simulate 200,000 users. The parameters are illustrative.

| | $p=0.5$: no credit | $p=0.5$: credit | $p=0.75$: no credit | $p=0.75$: credit |
|---|---|---|---|---|
| Observed gap | 0.588 | 0.559 | 0.724 | 1.214 |
| Causal effect on adopters | 0.176 | 0.164 | 0.446 | 0.473 |
| Selection | 0.411 | 0.395 | 0.278 | 0.741 |
| Mean surplus, population | 0.100 | 0.133 | 0.428 | 0.472 |
| Share using AI | 56.8% | 81.0% | 95.9% | 99.8% |

Table: Table 1. Credit expansion from $\bar d=0$ to $\bar d=0.6$.

Three points stand out. At $p=0.5$ without credit, the observed gap is more than three times the causal effect on adopters. Credit then raises mean surplus by a third while the observed gap falls. At $p=0.75$, the gap rises sharply, but mostly through selection, as the few remaining non-users become increasingly unrepresentative.

Across 1,158 random parameter combinations with both users and non-users present, the observed gap falls after the credit expansion in 67.5%, although surplus never falls. This share depends on the ranges sampled and is not an estimate of real-world frequency.

![Figure 3. Credit expansion and the observed gap.](credit_drift.png){width=6.3in}

# 5. Overconfidence and an experiment

With accurate beliefs, no user has a negative expected effect. Losses concentrated among low-ability users therefore require another ingredient.

**Proposition 4 (Overconfidence).** Let $\omega>0$. Users for whom $p<p_U\le\hat p$ and who do not check have a negative expected effect. Overconfidence also lowers the perceived value of checking, $(1-\hat p)qL$, and so discourages it.

*Proof.* Such users act because $U(\hat p)\ge0$, but receive $U(p)<0$. The second claim is immediate. $\square$

Setting $p=0.5$ and $\hat p=0.75$ yields a mean effect of $-0.038$, ranging from $-0.218$ in the lowest ability quintile to $+0.191$ in the highest. This resembles the *sign* pattern in Otis et al. (2023). It is not a calibration, and other explanations, including the authors' own evidence on the difficulty of the tasks chosen, may account for their finding.

| Arm | Mean effect | Net of program cost | Lowest quintile | Highest quintile |
|---|---|---|---|---|
| AI access only | −0.038 | −0.038 | −0.218 | 0.191 |
| AI + credit | 0.078 | 0.078 | −0.130 | 0.226 |
| AI + accurate beliefs | 0.100 | 0.100 | 0.025 | 0.215 |
| AI + beliefs + credit | 0.133 | 0.133 | 0.032 | 0.230 |
| AI + free checking | 0.330 | 0.103 | 0.331 | 0.329 |

Table: Table 2. Simulated effects by experimental arm, relative to no AI. Net figures charge the program only for the cost of checking.

![Figure 4. Simulated effects by ability quintile.](experiment.png){width=4.8in}

Free checking has the largest gross effect and is the most equalizing, but after its cost it performs about as well as correcting beliefs. In this parameterization, the combination of accurate beliefs and credit has the highest net effect.

**Design.** Randomize AI access, accuracy information, credit earmarked for checking, and free checking. Measure baseline ability, liquidity, beliefs about accuracy, and checking behavior. The model predicts:

1. Credit increases checking mainly among low-liquidity users.
2. Accuracy information reduces unchecked use and removes expected losses in the lowest quintile.
3. The value of credit is greatest at intermediate reliability, and fades as AI improves.

A natural alternative is that low-ability users check but fail to detect errors, so that $q$ rises with $a$. Free checking by an expert and credit for self-checking would then have sharply different effects.

# 6. Limitations and next steps

- Reliability, detection, and stakes are exogenous. AI may itself become a checker, with errors correlated with those of the original advice.
- Risk neutrality and unlimited liability are strong assumptions for poor households. Risk aversion would probably raise the value of checking, whereas limited liability would reduce it.
- The financing constraint applies only to checking, not to losses or to AI access.
- Learning from experience would allow beliefs to converge. Adding wealth dynamics would show whether a genuine trap can arise.
- The model needs calibration, ideally to experimental microdata.
- The literature review is preliminary. The related theory papers were consulted through their abstracts and must be read in full before any claim of novelty.

# References

Abalo, K. S. (2026). Ability, credit constraints, and the observed returns to child work. Working paper.

Catalini, C., Hui, X., and Wu, J. (2026). Some simple economics of AGI. arXiv:2602.20946.

Gan, L., and Gan, E. (2026). Maintaining human verification capacity under automation. arXiv:2609.38459.

Huang, L., Xiao, W., and Vishnoi, N. K. (2026). Delegation and verification under AI. arXiv:2603.02961.

Otis, N., Clarke, R., Delecourt, S., Holtz, D., and Koning, R. (2023). The uneven impact of generative AI on entrepreneurial performance. Working paper, OSF Preprints. Published version: *Management Science*, doi:10.1287/mnsc.2024.06909.

*The views expressed are those of the author and do not necessarily represent the views of the World Bank, its Executive Directors, or the governments they represent.*
