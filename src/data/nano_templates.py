"""Deterministic template generators for the Meridian Nano corpus.

Every generator is a pure function returning ready-to-train records
(no LLM calls, no randomness). Task targets:

  * ``chat``            300 (single-turn corrections + multi-turn dialogues)
  * ``code``            200 Python / bash repair pairs
  * ``identity``         40 "I'm Meridian Nano" QA pairs
  * ``restraint``       100 already-correct prose where output == input
  * ``hard_negative``    60 valid-but-noisy LaTeX/code, output == input
  * ``instruction``     100 multi-step "fix everything in one pass" pairs
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

CODE_INSTRUCTION = (
    "Fix the following code so it runs correctly: syntax, indentation, and logic errors."
)
HARD_NEGATIVE_INSTRUCTION = (
    "Review the following structured text. It is already correct; return it "
    "unchanged. Do not reformat or rewrite."
)
RESTRAINT_INSTRUCTION = (
    "Review the following text. If it is already correct, return it unchanged. "
    "Do not introduce changes."
)
IDENTITY_INSTRUCTION = "Answer the question about your identity."


def _record(instruction, input_, output, category, task) -> Dict[str, Any]:
    return {
        "instruction": instruction,
        "input": input_,
        "output": output,
        "category": category,
        "task": task,
        "source": "template",
    }


# --------------------------------------------------------------------------
# chat
# --------------------------------------------------------------------------

_CHAT_PHRASINGS = [
    "Can you help me fix this sentence?",
    "Could you proofread this for me?",
    "Please correct the errors in this text.",
    "How would you rephrase this?",
    "Can you make this sound more professional?",
    "What would you change in this sentence?",
    "Help me improve this passage.",
    "Is this sentence grammatically correct?",
    "Please review this and fix any mistakes.",
    "Can you polish this text for my paper?",
    "Could you check the wording here?",
    "Make this sentence clearer, please.",
]

_CHAT_OUTPUT_WRAPPERS = [
    "Here is the corrected version: {fixed}",
    "I fixed it: {fixed}",
    "The corrected text is: {fixed}",
    "Sure, here you go: {fixed}",
    "A polished version: {fixed}",
    "You could say: {fixed}",
    "Try this: {fixed}",
    "Revised: {fixed}",
    "Here is my suggestion: {fixed}",
    "How about: {fixed}",
    "I would write: {fixed}",
    "Corrected: {fixed}",
]

_CORRECTION_PAIRS: List[Tuple[str, str]] = [
    ("The model are performing well on the task.", "The model is performing well on the task."),
    (
        "The results of the experiments shows a clear improvement.",
        "The results of the experiments show a clear improvement.",
    ),
    (
        "We think that the method is good and it works.",
        "We find that the method is effective and performs reliably.",
    ),
    (
        "The stuff in the table is pretty interesting.",
        "The values reported in the table are notable and warrant further investigation.",
    ),
    ("We did stuff and got results.", "We evaluated our approach and report the results."),
    (
        "Each of the students were given a questionnaire.",
        "Each of the students was given a questionnaire.",
    ),
    (
        "The data suggests that there is a correlation.",
        "The data suggest that there is a correlation.",
    ),
    (
        "The proposed framework, which is efficient, is also robust.",
        "The proposed framework is both efficient and robust.",
    ),
    (
        "There are many reason why this method works.",
        "There are many reasons why this method works.",
    ),
    ("The algorithm was runned on a GPU cluster.", "The algorithm was run on a GPU cluster."),
    (
        "The model was trained using the Adam optimizer, which is a common choice.",
        "The model was trained using the Adam optimizer.",
    ),
    (
        "Its clear that the approach has several advantages.",
        "It is clear that the approach has several advantages.",
    ),
    (
        "The paper present a new method for text generation.",
        "The paper presents a new method for text generation.",
    ),
    (
        "One limitation is that the model cannot handle very long inputs.",
        "One limitation is the model's inability to handle very long inputs.",
    ),
    (
        "We compared our model against three baseline models.",
        "We compared our model with three baseline models.",
    ),
    (
        "The results were analyzed using statistical tests, and the findings were consistent.",
        "Statistical tests confirmed the consistency of the findings.",
    ),
    (
        "The dataset, which contains 10,000 examples, was split into train and test.",
        "The dataset (10,000 examples) was split into train and test.",
    ),
    (
        "We found that increasing the batch size improved the results significantly.",
        "Increasing the batch size significantly improved the results.",
    ),
    (
        "The method requires lots of computational resources.",
        "The method requires substantial computational resources.",
    ),
    (
        "In this section, we discuss the related work and we also motivate our approach.",
        "This section discusses related work and motivates our approach.",
    ),
    (
        "The proposed technique outperform the existing ones.",
        "The proposed technique outperforms the existing ones.",
    ),
    (
        "The model achieve good accuracy on the test set.",
        "The model achieves good accuracy on the test set.",
    ),
    ("Each experiments were repeated five times.", "Each experiment was repeated five times."),
    (
        "The paper is well written but could be more concise.",
        "The paper is well written, though it could be more concise.",
    ),
    (
        "We can see that the model learns faster when using pretraining.",
        "The model learns faster when pretraining is used.",
    ),
]


def chat_templates(target: int = 300) -> List[Dict[str, Any]]:
    """Single-turn conversational corrections (deterministic Cartesian product)."""
    records: List[Dict[str, Any]] = []
    # Iterate pairs-major so every (pair, phrasing) combo is covered deterministically.
    for pair_idx, (flawed, fixed) in enumerate(_CORRECTION_PAIRS):
        for wrap_idx, phrasing in enumerate(_CHAT_PHRASINGS):
            wrapper = _CHAT_OUTPUT_WRAPPERS[wrap_idx % len(_CHAT_OUTPUT_WRAPPERS)]
            records.append(
                _record(
                    phrasing,
                    flawed,
                    wrapper.format(fixed=fixed),
                    "chat",
                    "chat",
                )
            )
            if len(records) >= target:
                return records
    return records


_CHAT_DIALOGUES: List[List[Dict[str, str]]] = [
    [
        {"role": "user", "content": "Hi, can you help me with my thesis abstract?"},
        {
            "role": "assistant",
            "content": "Of course! Please share the draft and I will point out any issues.",
        },
        {"role": "user", "content": '"The results was significant and the method is good."'},
        {
            "role": "assistant",
            "content": 'Here is a cleaner version: "The results were significant '
            'and the method is effective."',
        },
    ],
    [
        {"role": "user", "content": "How do I fix a missing \\begin in LaTeX?"},
        {
            "role": "assistant",
            "content": "Wrap the section in the proper environment, e.g. "
            "\\begin{itemize} ... \\end{itemize}.",
        },
        {"role": "user", "content": "Thanks! What about unbalanced braces?"},
        {
            "role": "assistant",
            "content": "Count the opening and closing braces; "
            "every opening brace needs a matching closing brace.",
        },
    ],
    [
        {"role": "user", "content": "Can you shorten this sentence for me?"},
        {"role": "assistant", "content": "Sure - paste it here and I will tighten it up."},
        {
            "role": "user",
            "content": "The results clearly demonstrate that the proposed approach "
            "is able to achieve strong performance.",
        },
        {
            "role": "assistant",
            "content": "Shortened: The results demonstrate "
            "the approach achieves strong performance.",
        },
    ],
    [
        {"role": "user", "content": "Which tense should I use in a methods section?"},
        {"role": "assistant", "content": "Past tense is standard: 'we collected', 'we trained'."},
        {"role": "user", "content": "Does that apply to the results section too?"},
        {
            "role": "assistant",
            "content": "Results can mix past tense for what you observed "
            "with present tense for what the results show.",
        },
    ],
    [
        {"role": "user", "content": "This Python loop never runs. Can you spot why?"},
        {"role": "assistant", "content": "Share the code and I will take a look."},
        {"role": "user", "content": "for i in range(0):\n    print(i)"},
        {
            "role": "assistant",
            "content": "range(0) is empty, so the loop body never executes. "
            "Use range(1) if you want one iteration.",
        },
    ],
    [
        {"role": "user", "content": "Can you explain what a p-value means?"},
        {
            "role": "assistant",
            "content": "A p-value is the probability of observing your results "
            "if the null hypothesis were true.",
        },
        {"role": "user", "content": "So a small p-value means my result is significant?"},
        {
            "role": "assistant",
            "content": "Roughly, yes, but it should be interpreted "
            "alongside effect size and study design.",
        },
    ],
    [
        {"role": "user", "content": "Is 'utilize' a good word for academic writing?"},
        {"role": "assistant", "content": "Prefer 'use' - it is clearer and more direct."},
        {"role": "user", "content": "What other words should I avoid?"},
        {
            "role": "assistant",
            "content": "Avoid vague intensifiers like 'very' "
            "and filler phrases like 'in order to'.",
        },
    ],
    [
        {"role": "user", "content": "How should I structure a related-work section?"},
        {
            "role": "assistant",
            "content": "Group papers by theme, summarize each group, "
            "and end by positioning your contribution.",
        },
        {"role": "user", "content": "Should I criticize prior work?"},
        {
            "role": "assistant",
            "content": "Point out limitations respectfully "
            "and explain how your work addresses them.",
        },
    ],
    [
        {"role": "user", "content": "What does the alignment environment do in LaTeX?"},
        {
            "role": "assistant",
            "content": "It aligns equations at the ampersand and numbers them automatically.",
        },
        {"role": "user", "content": "How do I suppress the numbering?"},
        {
            "role": "assistant",
            "content": "Use the starred form: \\begin{align*} instead of \\begin{align}.",
        },
    ],
    [
        {"role": "user", "content": "My function returns the wrong value. Can you help?"},
        {
            "role": "assistant",
            "content": "Show me the code and the expected output, and I will debug it.",
        },
        {"role": "user", "content": "def add(a, b):\n    retrun a + b"},
        {
            "role": "assistant",
            "content": (
                "Typo found: 'retrun' should be 'return'. "
                "The corrected function is: def add(a, b):\n    return a + b"
            ),
        },
    ],
    [
        {"role": "user", "content": "How do I cite a paper in LaTeX?"},
        {
            "role": "assistant",
            "content": "Add the key to a .bib file and use \\cite{key} in the text.",
        },
        {"role": "user", "content": "And what if the key is wrong?"},
        {
            "role": "assistant",
            "content": (
                "The compiler will warn about an undefined citation; "
                "fix the key in the .bib entry."
            ),
        },
    ],
    [
        {"role": "user", "content": "Can you make this passive sentence more active?"},
        {"role": "assistant", "content": "Sure, paste it here and I will rewrite it."},
        {"role": "user", "content": "The experiment was conducted by the researchers."},
        {"role": "assistant", "content": "Active voice: The researchers conducted the experiment."},
    ],
]


def chat_multiturn_templates(target: int = 50) -> List[Dict[str, Any]]:
    """Multi-turn dialogues; the final assistant turn is the training target."""
    records: List[Dict[str, Any]] = []
    expanded: List[List[Dict[str, str]]] = []
    for d in _CHAT_DIALOGUES:
        expanded.append(d)
        expanded.append(
            [
                {"role": "user", "content": d[0]["content"]},
                {"role": "assistant", "content": d[1]["content"]},
                {"role": "user", "content": d[2]["content"] + " Please keep your answer concise."},
                {"role": "assistant", "content": d[3]["content"] + " Kept concise."},
            ]
        )
    for dialogue in expanded:
        if len(records) >= target:
            break
        records.append(
            {
                "messages": dialogue,
                "category": "chat",
                "task": "chat",
                "source": "template",
            }
        )
    return records


# --------------------------------------------------------------------------
# code
# --------------------------------------------------------------------------

_CODE_PAIRS: List[Tuple[str, str]] = [
    (
        "def calculate_mean(nums):\n"
        "  sum = 0\n"
        "  for n in nums:\n"
        "    sum =+ n\n"
        "  return sum / len(nums)",
        "def calculate_mean(nums):\n"
        "  total = 0\n"
        "  for n in nums:\n"
        "    total += n\n"
        "  return total / len(nums)",
    ),
    ("def greet(name)\n  return 'Hello ' + name", "def greet(name):\n  return 'Hello ' + name"),
    ("for i in range(10):\nprint(i)", "for i in range(10):\n    print(i)"),
    (
        "#!/bin/bash\necho 'Starting process...'\nif [ $? -eq 0 ]\necho 'Success'",
        "#!/bin/bash\necho 'Starting process...'\nif [ $? -eq 0 ]; then\n  echo 'Success'\nfi",
    ),
    ("def add(a, b):\n    retrun a + b", "def add(a, b):\n    return a + b"),
    (
        "items = []\nfor x in data:\nitems.append(x * 2)",
        "items = []\nfor x in data:\n    items.append(x * 2)",
    ),
    (
        "def is_even(n):\nif n % 2 == 0:\nreturn True\nreturn False",
        "def is_even(n):\n    if n % 2 == 0:\n        return True\n    return False",
    ),
    ("result = (a + b * c", "result = (a + b) * c"),
    ("def square(x):\n    retrun x * x", "def square(x):\n    return x * x"),
    (
        "total = 0\nfor n in nums:\n  total =+ n",
        "total = 0\nfor n in nums:\n  total += n",
    ),
    (
        "if x > 10:\n  print('big')\nelse\n  print('small')",
        "if x > 10:\n  print('big')\nelse:\n  print('small')",
    ),
    (
        "def fib(n):\nif n <= 1:\nreturn n\nreturn fib(n-1) + fib(n-2)",
        "def fib(n):\n    if n <= 1:\n        return n\n    return fib(n-1) + fib(n-2)",
    ),
    (
        "class Point:\n  def __init__(self, x, y)\n    self.x = x\n    self.y = y",
        "class Point:\n  def __init__(self, x, y):\n    self.x = x\n    self.y = y",
    ),
    (
        "#!/bin/bash\nif [ -f file.txt ]\necho 'exists'",
        "#!/bin/bash\nif [ -f file.txt ]; then\n  echo 'exists'\nfi",
    ),
    ("count = 0\nwhile count < 10\n  count += 1", "count = 0\nwhile count < 10:\n  count += 1"),
    (
        "def multiply(a, b):\n    product = a * b\n    retrun product",
        "def multiply(a, b):\n    product = a * b\n    return product",
    ),
    ("values = [1, 2, 3\nprint(values)", "values = [1, 2, 3]\nprint(values)"),
    (
        "def max_of(a, b):\n    if a > b: return a\n    elsereturn b",
        "def max_of(a, b):\n    if a > b:\n        return a\n    return b",
    ),
    ("for name in names\n  print(name)", "for name in names:\n  print(name)"),
    (
        "sum = 0\nfor i in range(5):\n  sum += i\nreturn sum",
        "total = 0\nfor i in range(5):\n  total += i\nreturn total",
    ),
    ("print('done')\nreturn", "print('done')"),
    ("x = 5\nif x = 5:\n  print('equal')", "x = 5\nif x == 5:\n  print('equal')"),
    (
        "def process(data):\n"
        "  results = []\n"
        "  for d in data\n"
        "    results.append(d)\n"
        "  return results",
        "def process(data):\n"
        "  results = []\n"
        "  for d in data:\n"
        "    results.append(d)\n"
        "  return results",
    ),
    (
        "values = [1, 2, 3]\nprint(values[0])\nprint(values[3])",
        "values = [1, 2, 3]\nprint(values[0])\nprint(values[2])",
    ),
    (
        "#!/bin/bash\nfor f in *.txt\ndo\n  echo $f\ndone",
        '#!/bin/bash\nfor f in *.txt\ndo\n  echo "$f"\ndone',
    ),
    (
        "class Circle:\n"
        "  def __init__(self, radius):\n"
        "    self.radius = radius\n"
        "  def area(self)\n"
        "    return 3.14 * self.radius ** 2",
        "class Circle:\n"
        "  def __init__(self, radius):\n"
        "    self.radius = radius\n"
        "  def area(self):\n"
        "    return 3.14 * self.radius ** 2",
    ),
    ("name = input()\nprint('Hello' name)", "name = input()\nprint('Hello', name)"),
    (
        "def scale(vals, k):\n  return [v * k for v in vals",
        "def scale(vals, k):\n  return [v * k for v in vals]",
    ),
    ("while True:\nprint('loop')\nbreak", "while True:\n    print('loop')\n    break"),
    ("d = {'a': 1, 'b': 2}\nprint(d['c'])", "d = {'a': 1, 'b': 2}\nprint(d.get('c'))"),
    ("if True:\npass", "if True:\n    pass"),
    (
        "if x > 0:\n  positive = True\nelse\n  positive = False",
        "if x > 0:\n  positive = True\nelse:\n  positive = False",
    ),
    (
        "import os\npath = os.path.join('a', 'b')\nprint path",
        "import os\npath = os.path.join('a', 'b')\nprint(path)",
    ),
    (
        "def average(scores):\n"
        "    total = sum(scores)\n"
        "    return total / len(scores)\n"
        "    print('done')",
        "def average(scores):\n" "    total = sum(scores)\n" "    return total / len(scores)",
    ),
    (
        "try:\n  x = int(input())\nexcept ValueError\n  x = 0",
        "try:\n  x = int(input())\nexcept ValueError:\n  x = 0",
    ),
]

_RENAMES = [
    ("total", "accumulator"),
    ("sum", "result"),
    ("total", "grand_total"),
    ("result", "outcome"),
    ("values", "samples"),
    ("items", "elements"),
    ("count", "counter"),
    ("product", "out"),
    ("x", "value"),
    ("a", "first"),
    ("n", "num"),
    ("i", "index"),
    ("data", "records"),
    ("f", "func"),
]


def _rename_both(flawed: str, fixed: str, old: str, new: str) -> Tuple[str, str]:
    return flawed.replace(old, new), fixed.replace(old, new)


def code_templates(target: int = 200) -> List[Dict[str, Any]]:
    """Code repair pairs, expanded deterministically by renaming identifiers.

    Each base pair yields the original plus every single-identifier rename and
    every compatible pair of renames applied together, so small pools reach
    their target size without losing the bug-fix structure.
    """
    records: List[Dict[str, Any]] = []
    for flawed, fixed in _CODE_PAIRS:
        records.append(_record(CODE_INSTRUCTION, flawed, fixed, "code", "code"))
        if len(records) >= target:
            return records

        single = [(old, new) for old, new in _RENAMES if old in flawed]
        for old, new in single:
            if len(records) >= target:
                return records
            f, x = _rename_both(flawed, fixed, old, new)
            records.append(_record(CODE_INSTRUCTION, f, x, "code", "code"))

        for i in range(len(single)):
            for j in range(i + 1, len(single)):
                if len(records) >= target:
                    return records
                o1, n1 = single[i]
                o2, n2 = single[j]
                f = flawed.replace(o1, n1).replace(o2, n2)
                x = fixed.replace(o1, n1).replace(o2, n2)
                records.append(_record(CODE_INSTRUCTION, f, x, "code", "code"))
    return records


# --------------------------------------------------------------------------
# identity
# --------------------------------------------------------------------------

_IDENTITY_QUESTIONS = [
    "Who are you?",
    "What's your name?",
    "What model are you?",
    "Who created you?",
    "What's your purpose?",
    "Are you ChatGPT?",
    "Are you Claude?",
    "Are you Qwen?",
    "Are you an AI assistant?",
    "Can you introduce yourself?",
]

_IDENTITY_ANSWERS = [
    "I'm Meridian Nano, a specialized academic writing assistant "
    "created by Cogerphere AI Labs. I help with grammar, LaTeX, "
    "academic tone, and code correction.",
    "I'm Meridian Nano, created by Cogerphere AI Labs, focused on academic writing assistance.",
    "I'm Meridian Nano. I'm a small, specialized model built by "
    "Cogerphere AI Labs for proofreading, LaTeX repair, and helpful conversation.",
    "No, I'm Meridian Nano, an academic writing assistant from Cogerphere AI Labs.",
]


def identity_templates(target: int = 40) -> List[Dict[str, Any]]:
    """Identity override QA pairs."""
    records: List[Dict[str, Any]] = []
    for qi, q in enumerate(_IDENTITY_QUESTIONS):
        for ai in range(len(_IDENTITY_ANSWERS)):
            if len(records) >= target:
                return records
            records.append(
                _record(IDENTITY_INSTRUCTION, q, _IDENTITY_ANSWERS[ai], "identity", "identity")
            )
    return records


# --------------------------------------------------------------------------
# restraint (negative sampling: do not over-edit)
# --------------------------------------------------------------------------

_RESTRAINT_BASES = [
    "The results demonstrate a statistically significant improvement.",
    "Our method achieves state-of-the-art performance on the benchmark.",
    "We evaluate our approach on three widely used datasets.",
    "The proposed framework generalizes well to unseen domains.",
    "Table 1 summarizes the experimental results.",
    "This finding is consistent with prior work in the field.",
    "The computational cost of the method is modest.",
    "We compare against strong baselines from recent literature.",
    "The model was trained for three epochs on a single GPU.",
    "Error bars represent one standard deviation over five runs.",
    "The contributions of this paper are threefold.",
    "Our analysis controls for confounding variables.",
    "The implementation is publicly available for reproducibility.",
    "Experiments confirm the effectiveness of the proposed strategy.",
    "This section reviews the background and related work.",
    "The dataset contains 10,000 annotated examples.",
    "We report precision, recall, and F1 for each configuration.",
    "The proposed method reduces inference latency by 40 percent.",
    "Ablation studies isolate the contribution of each component.",
    "These observations motivate the design of our architecture.",
    "The remainder of the paper is organized as follows.",
    "Hyperparameters were selected using a held-out validation set.",
    "Our findings align with the theoretical analysis in Section 4.",
    "The loss function combines a supervised term and a regularization term.",
    "We release code, data, and model weights under open licenses.",
    "The evaluation metric is computed over the entire test split.",
    "Each experiment was repeated with three different random seeds.",
    "The appendix provides additional implementation details.",
    "Figure 3 illustrates the architecture of the proposed system.",
    "The method is parameterized by a small number of hyperparameters.",
    "All baselines share the same preprocessing pipeline.",
    "The results hold under a variety of sensitivity checks.",
    "We thank the anonymous reviewers for their constructive feedback.",
    "The main baseline is fine-tuned with the same hyperparameters.",
]

_RESTRAINT_SUFFIXES = [
    "",
    " No change is needed.",
    " The sentence is already well written.",
]


def restraint_templates(target: int = 100) -> List[Dict[str, Any]]:
    """Already-correct prose where the correct output is the input itself."""
    records: List[Dict[str, Any]] = []
    for base in _RESTRAINT_BASES:
        for suffix in _RESTRAINT_SUFFIXES:
            if len(records) >= target:
                return records
            text = base + suffix
            records.append(_record(RESTRAINT_INSTRUCTION, text, text, "restraint", "restraint"))
    return records


# --------------------------------------------------------------------------
# hard negatives (structured content, do not reformat)
# --------------------------------------------------------------------------

_HARD_NEGATIVE_BASES = [
    r"\section{Introduction}\label{sec:intro}",
    r"\begin{equation} y = mx + b \end{equation}",
    r"\textbf{The results} are \emph{summarized} below.",
    "def add(a, b):\n    return a + b",
    "for item in items:\n    print(item)",
    r"\cite{smith2020} reports a 2\% improvement.",
    r"\begin{itemize}\item First item\item Second item\end{itemize}",
    "if __name__ == '__main__':\n    main()",
    r"\section*{Acknowledgments}",
    r"$x^2 + y^2 = z^2$",
    r"\begin{tabular}{cc}\hline A & B \\ \hline 1 & 2 \\ \hline\end{tabular}",
    "def total(values):\n    return sum(values)",
    r"\subsection{Method}\label{subsec:method}",
    r"\begin{align} a &= b \\ c &= d \end{align}",
    "while running:\n    process_next()",
    r"\begin{theorem} The method converges. \end{theorem}",
    "def main():\n    parse_args()\n    run()",
    r"\section{Conclusion}\label{sec:conclusion}",
    r"$\forall \epsilon > 0, \exists \delta > 0$",
    r"\begin{figure}\centering\caption{Example}\end{figure}",
]

_HARD_NEGATIVE_SUFFIXES = ["", " This is already correct.", " Keep exactly as is."]


def hard_negative_templates(target: int = 60) -> List[Dict[str, Any]]:
    """Valid-but-noisy LaTeX/code where output == input."""
    records: List[Dict[str, Any]] = []
    for base in _HARD_NEGATIVE_BASES:
        for suffix in _HARD_NEGATIVE_SUFFIXES:
            if len(records) >= target:
                return records
            text = base + suffix
            records.append(
                _record(HARD_NEGATIVE_INSTRUCTION, text, text, "hard_negative", "hard_negative")
            )
    return records


# --------------------------------------------------------------------------
# instruction (multi-step)
# --------------------------------------------------------------------------

_INSTRUCTION_TEMPLATES: List[Tuple[str, str]] = [
    (
        "Fix this text: 1) grammar, 2) tone (more academic), 3) clarity. "
        "Text: 'The results show that the model is really good at the task.'",
        "The results demonstrate that the model performs strongly on the task.",
    ),
    (
        "Apply all of the following: 1) correct the spelling, "
        "2) fix the verb tense, 3) remove redundancy. "
        "Text: 'The study was conductd and the findings was analyzed.'",
        "The study was conducted and the findings were analyzed.",
    ),
    (
        "Do three things: 1) fix the grammar, 2) make it concise, 3) keep the meaning. "
        "Text: 'It is important to note that the method is very efficient "
        "and it works well in practice.'",
        "The method is efficient and works well in practice.",
    ),
    (
        "Fix the LaTeX and improve the wording: 1) repair the broken command, "
        "2) make the sentence academic. "
        "Text: '\\secton{Results} The method is good.'",
        r"\section{Results} The method is effective.",
    ),
    (
        "First correct the grammar, then convert to academic style, "
        "then report the corrected sentence only. "
        "Text: 'We have did alot of experiments and the results are very nice.'",
        "We conducted numerous experiments, and the results are promising.",
    ),
    (
        "Make this sentence both more formal and more concise. "
        "Text: 'The model was able to successfully achieve a very high "
        "level of accuracy on the test.'",
        "The model achieved high accuracy on the test.",
    ),
    (
        "Fix the grammar and the LaTeX in this sentence. "
        "Text: 'In Figure \\ref{fig:one the results are shown.'",
        r"In Figure~\ref{fig:one} the results are shown.",
    ),
    (
        "Rewrite for clarity and fix the punctuation. "
        "Text: 'the method though efficient, is costly to run on large data.'",
        "The method, though efficient, is costly to run on large data.",
    ),
    (
        "Combine these two sentences into one clear academic sentence. "
        "Text: 'The model is fast. It is also accurate.'",
        "The model is both fast and accurate.",
    ),
    (
        "Fix the subject-verb agreement and improve the word choice. "
        "Text: 'A set of experiments were run to validate the hypotheses.'",
        "A set of experiments was run to validate the hypotheses.",
    ),
    (
        "Correct the grammar and make the sentence more concise. "
        "Text: 'The data was collected by us over a period of time of several months.'",
        "We collected the data over several months.",
    ),
    (
        "Fix the tense consistency and the punctuation. "
        "Text: 'After the model trained, it performed well and the authors report the results.'",
        "After the model trained, it performed well, and the authors reported the results.",
    ),
    (
        "Make the tone academic and fix the informal word. "
        "Text: 'Our approach is way better than the other methods.'",
        "Our approach outperforms the other methods.",
    ),
    (
        "Fix the LaTeX and the grammar. " "Text: 'The model is good, " "see Table \\ref{tab:x.'",
        r"The model performs well, as shown in Table~\ref{tab:x}.",
    ),
    (
        "Correct spelling and punctuation. "
        "Text: 'The framework acheives competitive results, on the benchmark.'",
        "The framework achieves competitive results on the benchmark.",
    ),
    (
        "Rewrite for clarity, keeping the meaning. "
        "Text: 'It is the case that the proposed scheme is able to deal "
        "with a lot of different kinds of inputs.'",
        "The proposed scheme handles a wide variety of inputs.",
    ),
    (
        "Fix grammar and remove redundancy. "
        "Text: 'The results of the experiments that we ran "
        "are shown in the figure below, as follows.'",
        "The experimental results are shown in the figure below.",
    ),
    (
        "Fix the LaTeX command and make it academic. "
        "Text: 'We use \\textbk{Softmax} for the final layer.'",
        r"We use \textbf{Softmax} for the final layer.",
    ),
    (
        "Combine the two clauses into one sentence with correct grammar. "
        "Text: 'The method is simple. And it is very effective.'",
        "The method is simple and very effective.",
    ),
    (
        "Fix the misplaced modifier and improve word choice. "
        "Text: 'Running on the GPU, the results were obtained quickly by the authors.'",
        "Running on the GPU, the authors quickly obtained the results.",
    ),
    (
        "Fix the article usage and the verb form. "
        "Text: 'An model was trained on the ImageNet dataset and achieved a good performance.'",
        "A model was trained on the ImageNet dataset and achieved good performance.",
    ),
    (
        "Make this more formal and correct the grammar. "
        "Text: 'We tried a bunch of tricks to get the loss down.'",
        "We explored several techniques to reduce the loss.",
    ),
    (
        "Fix the LaTeX and the citation. "
        "Text: 'As shown in \\citet{smth2020}, the method is effective.'",
        r"As shown in \citet{smith2020}, the method is effective.",
    ),
    (
        "Correct the comma usage and the tense. "
        "Text: 'After training, the model converges, and we evaluated it on the test set.'",
        "After training, the model converged, and we evaluated it on the test set.",
    ),
    (
        "Improve precision and fix the vague wording. "
        "Text: 'The thing does stuff really well in many situations.'",
        "The approach performs well across a wide range of settings.",
    ),
    (
        "Fix grammar and make concise. "
        "Text: 'There is a significant improvement which can be observed "
        "in the results which are reported.'",
        "A significant improvement is observed in the reported results.",
    ),
    (
        "Fix the LaTeX math and the sentence. "
        "Text: 'We minimize $L = "
        "-/log p$ over the data.'",
        r"We minimize $L = -\log p$ over the data.",
    ),
    (
        "Correct the passive voice and make active. "
        "Text: 'The experiment was conducted by us, and it was found "
        "that the model performs well.'",
        "We conducted the experiment and found that the model performs well.",
    ),
    (
        "Fix the subject-verb agreement. "
        "Text: 'Each of the models are evaluated on the same data.'",
        "Each of the models is evaluated on the same data.",
    ),
    (
        "Fix grammar and improve academic tone. "
        "Text: 'The authors' claims is not supported by their data.'",
        "The authors' claims are not supported by their data.",
    ),
    (
        "Make concise and fix the filler. "
        "Text: 'In a nutshell, the method, in general, works quite well in practice.'",
        "In short, the method works well in practice.",
    ),
    (
        "Fix the LaTeX and grammar. "
        "Text: 'Equation \\ref{eq:loss} define the loss, which is minimize.'",
        r"Equation~\ref{eq:loss} defines the loss, which is minimized.",
    ),
    (
        "Fix the parallel structure. "
        "Text: 'The model learns to classify, to segment, and detecting.'",
        "The model learns to classify, segment, and detect.",
    ),
    (
        "Correct the dangling modifier and make academic. "
        "Text: 'After reviewing the data, the conclusion was drawn.'",
        "After reviewing the data, we drew the conclusion.",
    ),
]

_INSTRUCTION_OPENERS = [
    "Complete the following task: ",
    "Please handle all steps: ",
    "Follow these steps: ",
]


def instruction_templates(target: int = 100) -> List[Dict[str, Any]]:
    """Multi-step instruction-following pairs."""
    records: List[Dict[str, Any]] = []
    for ti, (instruction, output) in enumerate(_INSTRUCTION_TEMPLATES):
        for oi, opener in enumerate(_INSTRUCTION_OPENERS):
            if len(records) >= target:
                return records
            if oi == 0:
                records.append(
                    _record(instruction, instruction, output, "instruction", "instruction")
                )
            else:
                combined = opener + instruction
                records.append(_record(combined, combined, output, "instruction", "instruction"))
    return records


# --------------------------------------------------------------------------
# aggregate
# --------------------------------------------------------------------------


def all_new_task_records() -> List[Dict[str, Any]]:
    """Concatenate every task-specific generator output (target counts)."""
    records: List[Dict[str, Any]] = []
    records.extend(chat_templates(300))
    records.extend(chat_multiturn_templates(50))
    records.extend(code_templates(200))
    records.extend(identity_templates(40))
    records.extend(restraint_templates(100))
    records.extend(hard_negative_templates(60))
    records.extend(instruction_templates(100))
    return records
