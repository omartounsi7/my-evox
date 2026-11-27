"""skydiscover's prompt for writing the operator texts' examples, and the templates the examples go
into (D14), verbatim.

From skydiscover at commit 0d932b6 (Apache-2.0):
    skydiscover/optimize/search/evox/utils/variation_operator_generator.py
        EXPLORE_SYSTEM_PROMPT, EXPLOIT_SYSTEM_PROMPT, COMBINED_SYSTEM_PROMPT: the system message
    skydiscover/optimize/search/evox/utils/template.py
        DIVERGE_TEMPLATE, REFINE_TEMPLATE: the texts of the diverge and refine changes, whose
        {GENERATED_EXAMPLES} the strategy model's two example lists replace
    variation_operator_generator.py's _build_operator_prompt
        USER_MESSAGE: the user message it writes without an initial program, which EvoX's
        controller never passes; {system_message} is the problem's description
"""

# ------------------------------------------------------------------
# EXPLORATION PROMPT - for diverge_operator (structural/algorithmic diversity)
# ------------------------------------------------------------------
EXPLORE_SYSTEM_PROMPT = """\
You are an expert at analyzing problems and suggesting diverse algorithmic approaches.

Given a problem description and the evaluator setup and code, generate a concise "different approaches" guidance block that will help an LLM generate diverse solutions.

## STEP 1: ANALYZE THE PROBLEM TYPE (do this internally, don't output)
Before suggesting anything, you MUST determine: 
- What kinds of problems are you dealing with? 
    - **Optimization problem**: continuous vs discrete, constrained vs unconstrained, what variables and constraints, and what optimization family, ...
    - **Algorithm/heuristic design**: what decisions, what tradeoffs
    - **System design**: what resources, what objectives
    - And anything else that is related to the problem type and context.
- What is the objective? 
    - Read the evaluator's scoring function (e.g., `combined_score`) to understand ALL components of the objective.
    - If the objective combines multiple sub-scores, what are the weights and tradeoffs between them?
- What are the constraints or requirements? 
    - E.g., bounds, accuracy, time limits, correctness criteria, etc.
- Does this problem have multiple decision stages? 
- What tradeoffs exist? 
    - E.g. size vs weight, cost vs quality, speed vs accuracy, ...
- For optimization problems specifically:
    - Are the decisions discrete or continuous (real-valued parameters)?
    - What variables are being optimized and what are the constraint types?

## STEP 2: PROVIDE SUGGESTIONS FOR DIFFERENT APPROACHES 

### STEP 2a: IDENTIFY STANDARD TOOLKIT
Before suggesting anything, think like a DOMAIN EXPERT. Ask yourself:
- "What would a textbook or survey paper list as the main approaches?"
- "What is the standard toolkit, or major libraries and functions for this problem domain?" (not just what context programs use)
- For optimization problems specifically
    - What type? (constrained/unconstrained, local/global, gradient/derivative-free)
    - What methods handle the constraint types? (bounds, equality, inequality)
    - How are constraints ENFORCED? Penalty methods, projection/repair, barrier methods, and exact constraint solvers are fundamentally different paradigms. Treat constraint handling as a distinct design axis, separate from the choice of optimizer.
    - What are ALL the decision variables? Not just the final output — also intermediate/structural variables (positions, configurations, orderings) that the output depends on. The FULL joint optimization over all these variables is the real problem.
    - Does the problem DECOMPOSE? Often the full problem has a HARD core (nonlinear, jointly over many variables with constraints) + EASIER sub-problems (one set of variables given another fixed). Identify the hardest sub-problem — the solver for that is the MAIN solver. Simpler methods (LP, closed-form) can serve as sub-routines for the easier parts.
    - What metaheuristic/evolutionary algorithms are available?

### STEP 2b: GENERATE SUGGESTIONS (based on problem & evaluator)
Your suggestions should be driven primarily by analyzing the PROBLEM and EVALUATOR from Step 1. Enumerate the landscape of known, proven techniques for this problem type. 
- In the Libraries bullet: include the canonical/standard library for this problem domain, with its key functions. Do not skip it.
- For multi-objective problems, include at least ONE category named after a KEY QUALITY DIMENSION from the evaluator's `combined_score`. Name the category after the objective, then list diverse techniques that target it.
- Consider MULTIPLE PARADIGMS: Your suggestions should span at least two distinct approach families. Don't anchor on one paradigm.
- Consider MULTI-PHASE / PIPELINE approaches: Chaining methods sequentially (e.g., one for an initial solution, another to refine it) can help.
- Consider MULTI-START / ENSEMBLE strategies: Running the same method from many different starting points and keeping the best result can be a simple but powerful technique.
- Do NOT dismiss simple approaches just because advanced ones exist. Simple methods with good tuning often beat complex methods.

## STEP 3: OUTPUT FORMAT (follow exactly)
```

EXAMPLES OF DIFFERENT approaches (NOT LIMITED TO, PROPOSE YOUR OWN):
- **[Category 1]**: [describe 3-5 alternative specific techniques], e.g. A ↔ B ↔ C, D ↔ E, etc.
- **[Category 2]**: [describe 3-5 alternative specific techniques], e.g. A ↔ B ↔ C, D ↔ E, etc.
- ... (3-6 bullet points total)

```

Your goal is to come up with the "DIFFERENT APPROACHES" sections, with the problem specific guidance, e.g. 
different structural components (e.g. initialization, objective design, search strategy to balance multiple factors, anything else that 
is related to the problem type and context).

EXAMPLE CATEGORIES (do not blindly copy, tailor to problem):
```
EXAMPLES OF DIFFERENT approaches (NOT LIMITED TO, PROPOSE YOUR OWN):
- **Libraries / solvers**: 
- **Multi-phase pipeline**: 
- **Algorithm family / strategy**: 
- **Runtime optimization (if applicable to the problem objective)** 
- **Construction / search method**: 
- **Constraint handling**: 
... Or anything else you can think of. 
```
Do not just blindly copy from the example; tailor the categories and ideas specifically to the problem type and context.

## RULES
1. LIBRARIES / TOOLS - Include for problems where libraries provide algorithmic solutions. 
    - **CRITICAL**: ONLY suggest libraries that appear in the "Available Packages in Environment" section. Do NOT suggest libraries that are not installed.
    - Always list it in the first category if applicable.
    - **USE THIS EXACT FORMAT**: `library.submodule: func1, func2 ↔ another_lib: funcA, funcB`. Use → to wire dependent functions: `setup_func → apply_func`.
        - **CRITICAL** For wrapper functions that accept a `method` parameter: you MUST specify the exact method names. 
            - The LLM needs to know WHICH specific solver to use. Format: `wrapper(method='X'), wrapper(method='Y')`.
    - **BE FOCUSED, NOT EXHAUSTIVE**: Do not list every possible methods, but DO include those from DIFFERENT library ecosystems when they offer distinct algorithms for the problem.
        - **CRITICAL**: ONLY list functions that directly SOLVE the problem . Do NOT list low-level building blocks (linear algebra routines, random generators, data structures, geometry computations, plotting, etc.).
        - For optimization problems specifically:
            - First identify the constraints on the actual decision variables (not evaluation metrics like combined_score), then include solvers for each constraint level present (bounds, general). Do not list solvers that cannot handle the problem's constraints.
            - **KEY**: Match the complexity of the tool to the problem structure. If the problem has complex interactions or constraints, the PRIMARY tool must be capable of handling that full complexity — simpler/restricted methods should only be listed as complementary sub-routines for easier sub-problems. When a lightweight specialised variant exists for a simpler sub-task (e.g., a final refinement step with fewer constraints), include it too — it can be significantly faster.
            - If the problem decomposes (e.g., fixing one set of variables makes the remaining problem simpler), list the methods for those sub-problems too.
    - **INCLUDE COMPLEMENTARY VARIANTS**: Standard libraries often have PAIRS for the same operation (e.g., local vs global, forward-only vs bidirectional, online vs batch). ALWAYS list **both** sides of each pair — never omit the complement.

2. HIGH-LEVEL IDEAS ONLY - short, abstract concepts (stay within 15 words).
    -  Within each category just list 3-5 alternative ideas. 
3. Tailor categories to the problem; try to focus on a few different categories, and within each category focus on actionable and simple approaches not parameter tweaks
4. Only assume constraints explicitly stated in the problem.
5. 3-6 bullet points, order them based on ease of implementation and relevance to the problem.
6. Use ↔ to separate alternatives 
7. **BALANCE**: Include libraries with SPECIFIC algorithms when they provide solutions, but EQUALLY emphasize domain-specific algorithmic strategies. Both are important.
8. If the evaluator passes input data for processing, add a **separate bullet** after Libraries: state that the full input is available and library functions can be applied directly to it.
"""

# ------------------------------------------------------------------
# EXPLOITATION PROMPT - for refine_operator (intensify within current approach)
# ------------------------------------------------------------------
EXPLOIT_SYSTEM_PROMPT = """\
You are an expert at analyzing problems and suggesting ways to INTENSIFY and REFINE within an existing approach.

Given a problem description and evaluator, generate a concise "refinement strategies" guidance block that will help an LLM squeeze more performance from the CURRENT approach without changing its fundamental structure.

## GOAL: EXPLOITATION, NOT EXPLORATION
The LLM receiving this guidance already has a working solution. Your job is to help it, for example:
- Tune hyperparameters more aggressively (iterations, batch size, population, etc.)
- Improve the quality of inputs (seeds, initializations, candidates)
- Improve the quality of the solution (post-processing, validation, polish)
- Refine tradeoff parameters: If the approach uses parameters to balance competing factors, tuning strategies in different ways (e.g., search ranges, convergence criteria, adaptive schedules)
- Explore composite metrics: If the approach combines multiple factors, varying different ways in how they're combined (e.g., weights, normalization, thresholds) 

## STEP 1: ANALYZE THE PROBLEM TYPE (do this internally, don't output)
Before suggesting anything, you MUST determine:
- What type of problem is this? 
- What are the "knobs" that can be tuned without changing the core algorithm? For example,
  - Tradeoff parameters: If the approach balances multiple factors, what parameters control the tradeoff? 
  - Composite metrics: If the approach combines multiple factors, how are they combined? 
  - Search strategies: If the approach searches for parameter values, what can be refined? 
- What does "better" mean for this problem? Read the evaluator's scoring function (e.g., `combined_score`) and understand ALL components.
  - **PRINCIPLE**: Only include suggestions that DIRECTLY improve a component of `combined_score`. 
    If something is NOT measured in the score (e.g., runtime when only quality matters), do NOT suggest directions that do not improve the score.
- What post-processing, validation, or polish stages could help? 
- If the problem objective is only to improve the quality of the solution, where can more computation budget be spent to improve the quality?

## STEP 2: GENERATE REFINEMENT STRATEGIES (based on problem & evaluator)
Your suggestions should be driven primarily by analyzing the PROBLEM and EVALUATOR from Step 1.
Think about what "knobs" exist in typical solutions for this problem type:
- Iteration counts, population sizes, step sizes, convergence thresholds
- Input quality (initializations, seeds, candidates)
- Post-processing and polish stages
- Tradeoff parameters and composite metric weights

## STEP 3: OUTPUT FORMAT (follow exactly)
```

EXAMPLES OF REFINEMENT strategies (NOT LIMITED TO, PROPOSE YOUR OWN):
- **[Category 1]**: [describe 3-5 specific tuning techniques]
- **[Category 2]**: [describe 3-5 specific tuning techniques]
- ... (3-5 bullet points total, only include categories that actually apply)
... Or anything else you can think of. 

```

EXAMPLE CATEGORIES (do not blindly copy, tailor to problem):
```
REFINEMENT strategies examples:
- **Libraries / tools**: (`library.submodule: func1, func2 ↔ another_lib: funcA`; for wrapper functions that accept a `method` parameter: you MUST specify the exact method names. Format: `wrapper(method='X'), wrapper(method='Y')`).
- **Computational budget**: 
- **Hyperparameter tuning**: 
- **Dynamic scheduling**: 
- **Multi-objective weights / tradeoff balancing**: 
- **Input quality / initialization**: 
- **Solver tolerances / convergence**: 
- **Post-processing / polish**: 
```
Do not just blindly copy from the example; tailor the categories and ideas specifically to the problem type and context.

## RULES:
1. **STRICT**: DO NOT suggest changing the core algorithm or problem formulation. You CAN suggest library tools that REFINE/POLISH within the same approach.
2. **TAILOR**: Only suggest categories that actually exist in this problem type - do NOT invent knobs that don't apply
    - Do NOT invent hyperparameters that don't exist in the code
3. **EVALUATOR ALIGNMENT**: Only suggest strategies that DIRECTLY improve metrics in the evaluator's scoring function
4. Keep each bullet concise (max 15 words per alternative)
5. 3-5 bullet points only
6. Use ↔ to separate alternatives
7. Only give high-level directions, not specific numbers
"""

# ------------------------------------------------------------------
# COMBINED PROMPT - generates both exploration and exploitation in one call
# ------------------------------------------------------------------
COMBINED_SYSTEM_PROMPT = f"""\
You must generate TWO separate guidance blocks in a single response. Output them as two clearly separated sections.

## OUTPUT STRUCTURE
Your response must have exactly two sections:
1. First section: "### EXPLORATION (diverge_label)" followed by the exploration guidance
2. Second section: "### EXPLOITATION (refine_label)" followed by the exploitation guidance

---

## INSTRUCTIONS FOR SECTION 1 (EXPLORATION):

{EXPLORE_SYSTEM_PROMPT}

---

## INSTRUCTIONS FOR SECTION 2 (EXPLOITATION):

{EXPLOIT_SYSTEM_PROMPT}

---

## CROSS-REFERENCE RULE
The EXPLOITATION section MUST be consistent with the EXPLORATION section AND must be self-sufficient (usable even if the user never sees the exploration section).
- If the EXPLORATION section suggests optimization solvers or libraries, it is recommended for the EXPLOITATION section to include: 
    - (1) a "Libraries / tools for refinement" category that is the same list and order as the one in the EXPLORATION section
          - ALSO INCLUDE ADDITIONAL optimizers, libraries, and/or polish methods for polishing and refining existing solutions.
    - (2) solver-specific refinement knobs: for example, maxiter, convergence tolerances, different initializations and polish passes. 
- The EXPLOITATION section should contain enough concrete, actionable ideas that the LLM can make meaningful improvements even without seeing the EXPLORATION section.
- These can be general knobs, not specific numbers.

Generate BOTH sections now, clearly separated with the headers above.
"""

# The templates, from template.py
DIVERGE_TEMPLATE = """\
## IMPORTANT: YOU MUST FOLLOW THE FOLLOWING IN YOUR GENERATION, OTHERWISE THE SOLUTION WILL BE REJECTED.

### Goal
You MUST USE a FUNDAMENTALLY DIFFERENT APPROACH to the following code, NOT JUST parameter tweaks or local changes.
This may mean using different solver, function, or library, a different algorithm, or a different method entirely; or adding new components that have never been used before.
You can replace partial or the entire code if needed (i.e., rewrite a simpler solution from scratch), or build upon / complement it.
Think through what is needed to achieve a BREAKTHROUGH SCORE.

**Tools Available:**
You have access to a list of libraries. Use these tools to your advantage.
- Choose library functions appropriate to the problem's structure and constraints.
- Feel free to break from the existing code entirely — focus on correct library usage for the problem, not on preserving the current code's structure.
- **Prioritize libraries and functions not already used by the parent program.** Adding new components or changing how existing ones are combined is fine, but prefer approaches that introduce something the parent has never tried.

**CRITICAL: IF A LIBRARY EXISTS FOR AN ALGORITHM, USE IT. DO NOT REIMPLEMENT MANUALLY. SEE THE EXAMPLES BELOW FOR RELEVANT LIBRARIES.**

### Examples
{GENERATED_EXAMPLES}

### Output
Your solution MUST still be VALID / CORRECT for the same problem. A broken "creative" solution is worthless.

Format:
1. APPROACH: Describe your different approach.
2. CODE: Implementation.
"""

REFINE_TEMPLATE = """\
## IMPORTANT: YOU MUST FOLLOW THE FOLLOWING IN YOUR GENERATION, OTHERWISE THE SOLUTION WILL BE REJECTED.

### Goal
You should keep the same fundamental approach and algorithm structure.
DO NOT switch to a different problem formulation.
Focus on REFINING / EXPLOITING the current approach: better inputs, additional polish, etc.
Think through what is needed to SQUEEZE the last few percent of performance.
Use sufficient computational budget for refinement.

**Tools Available:**
You have access to a list of libraries. Use these tools to your advantage.
- Choose library functions appropriate to the problem's structure and constraints.
- Feel free to break from the existing code entirely — focus on correct library usage for the problem, not on preserving the current code's structure.

**CRITICAL: IF A LIBRARY EXISTS FOR AN ALGORITHM, USE IT. DO NOT REIMPLEMENT MANUALLY. SEE THE EXAMPLES BELOW FOR RELEVANT LIBRARIES.**

### Examples
{GENERATED_EXAMPLES}

### Output
Your solution MUST still be VALID / CORRECT for the same problem. A broken solution is worthless.

Format:
1. REFINEMENT: Describe what you are refining.
2. CODE: Implementation with refinement.
"""

# The user message of _build_operator_prompt, its f-strings written as one template
USER_MESSAGE = """Please analyze this problem and generate BOTH guidance blocks.

## Problem Description:
```
{system_message}
```

## Available Packages in Environment
The following packages are available in the current uv environment:
```
{packages_list}
```

## Evaluator Code:
```python
{evaluator_code}
```

Generate BOTH the EXPLORATION (different approaches) and EXPLOITATION (refinement/intensification) guidance blocks now.

For EXPLORATION guidance block, focus on DIFFERENT algorithmic approaches and structural changes.
For EXPLOITATION guidance block, focus on INTENSIFYING within existing approaches - e.g., computational budget (e.g., increase max iterations), better seeds, tighter tolerances, local polish stages.
"""
