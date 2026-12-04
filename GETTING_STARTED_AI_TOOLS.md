# Getting Started with AI Tools

**CS668 Analytics Capstone Project · Pace University**

For many of you this is the first time using a coding assistant like **Claude Code**.
That is expected, and it is worth a short guide, because the difference between someone
who gets a lot out of these tools and someone who gets very little is almost never
about how much they already knew. It is about how they ask.

This matters more in this course than in most, because the capstone is self-directed.
Nobody hands you a starter repository. You choose a question, find your own data, and
build whatever answering it requires — which means you will spend the semester working
with libraries, file formats, and error messages that nobody taught you. A tool that
explains things on demand is the difference between that being exciting and that being
a wall.

This file is a set of habits, not rules. Read it once, try three or four of the
prompts, and come back to it when something isn't working.

---

## Table of Contents

- [First, the one that matters](#first-the-one-that-matters)
- [Prompts that change the answer you get](#prompts-that-change-the-answer-you-get)
  - [Calibrate the explanation to you](#calibrate-the-explanation-to-you)
  - [Ask whether it is even a good idea](#ask-whether-it-is-even-a-good-idea)
  - [Control the length](#control-the-length)
- [Prompts for Python and environments](#prompts-for-python-and-environments)
- [Prompts for data you did not collect](#prompts-for-data-you-did-not-collect)
- [Prompts for understanding code you did not write](#prompts-for-understanding-code-you-did-not-write)
- [Markdown is the format these tools read best](#markdown-is-the-format-these-tools-read-best)
  - [Mermaid diagrams](#mermaid-diagrams)
  - [LaTeX math](#latex-math)
  - [Learning these without a tutorial](#learning-these-without-a-tutorial)
- [Using it as a tutor, not a ghostwriter](#using-it-as-a-tutor-not-a-ghostwriter)
- [A short checklist](#a-short-checklist)

---

## First, the one that matters

**Say what's actually in your head, then ask for the register you want.**

Most people write a stiff, formal question because it feels like the "right" way to
talk to a computer. You get a stiff, formal answer back — usually one pitched above
where you are, full of terms you'd have to look up.

Instead, ramble. Say the confused version. Then add one sentence at the end that tells
it how to answer you:

> I'm trying to figure out whether my project idea is actually a research question or
> just a topic. It's something about predicting hospital readmissions, I don't really
> know what I'd be measuring or what counts as an answer. **Is this feasible in one
> semester? Can you explain the difference to me like I'm 18 years old?**

That last sentence does most of the work. You are naming your audience, and naming an
audience is the single most reliable way to change the level an explanation comes back
at. "Explain it like I'm 18" reliably produces something you can actually read;
"explain this to me" does not.

You are not being graded on how you phrase a prompt. Nobody sees it. Write badly and
finish the thought.

---

## Prompts that change the answer you get

### Calibrate the explanation to you

Name your actual gap. These all produce different answers, and the difference is not
politeness — it is the level the explanation is pitched at:

> Explain it like I'm 18.

> I know basic Python but I've never used a database. Start there.

> I understand what a p-value is supposed to mean but I've never chosen a test. Which
> one does my question need, and why that one?

Being specific about what you *do* know is as useful as being specific about what you
don't. It stops the answer re-teaching you things and skipping the part you needed.

### Ask whether it is even a good idea

This is the prompt most people never use, and it is the one with the highest payoff in
this course. Your proposal fixes the question you will spend fourteen weeks answering.
Finding out in week ten that the data does not exist is the most expensive mistake
available to you.

> Here's my research question: *(paste it)*. **Is this feasible for one person in one
> semester?** What would I need that I probably can't get? Push back on it.

> What's wrong with this plan? Argue the other side.

> Before I start: what does the data for this actually have to look like, and does a
> public dataset like that exist?

A tool that only ever agrees with you is useless. Ask it to disagree, explicitly.

### Control the length

> In two sentences.

> Give me the one-paragraph version first, then I'll ask for detail.

> Just the code, no explanation — I'll ask if I don't follow it.

Long answers are not better answers. Ask for the short one and drill in.

---

## Prompts for Python and environments

Environment setup is where most people lose their first afternoon. These tools are
genuinely good at it — it's exactly the kind of fiddly, well-documented work they
handle well.

> I want to set up a Python project for my capstone, with a virtual environment and a
> `requirements.txt`. Can you do it for me and explain what each step did?

> I'm getting `ModuleNotFoundError: No module named 'pandas'` and I don't understand
> why. Here's the full error: *(paste the whole thing, not a summary)*

> What is the difference between `pip install` and a virtual environment? Explain it
> like I'm 18.

**Paste the entire error message, including the traceback.** Summarising it ("it says
something about a module") throws away the part that identifies the problem. The
traceback is the most information-dense thing you will ever hand these tools.

One habit worth forming on day one: whatever you install, record it.

> Look at my project and generate a `requirements.txt` with pinned versions for
> everything I'm actually importing.

The rubric asks for a repository someone else can run. That is almost entirely a
question of whether your dependencies are written down.

---

## Prompts for data you did not collect

The capstone stands or falls on the data, and real data is messy in ways no tutorial
dataset is. This is where these tools earn their keep.

> Here are the first 20 rows of my CSV: *(paste them)*. What's in this, what looks
> wrong, and what would you check before trusting it?

> I have missing values in three columns. Walk me through the options, and tell me
> which one I'd have to **justify in a methodology section** — I have to defend this
> choice in writing.

> Write me a data dictionary for this dataset: every column, its type, its units, and
> what it means. I'll correct the ones you guess wrong.

That last one is worth doing early. The Research-track rubric asks for a complete data
dictionary, and the App-track rubric asks for a documented schema — both are far easier
to write while the data is still fresh in your head than three months later.

**Never let it invent data.** If you ask for a dataset and it produces plausible-looking
numbers, those numbers are fabricated. Ask for *sources* instead:

> Where would I find real public data on this? Give me actual repositories and
> datasets I can go and check, not examples.

---

## Prompts for understanding code you did not write

> Can you pull this GitHub URL — *(paste the URL)* — and explain what this repo is
> about? Make it simple.

> Read this folder. I want you to create a **mermaid diagram** to help me understand
> the system architecture.

> Read `analysis.py` and tell me what it does, where it's fragile, and which function
> I'd change first if I wanted to add a second model.

That middle one is worth trying even if you've never heard of mermaid. Asking for a
diagram forces a different kind of answer than asking for a description — it has to
commit to what the actual pieces are and how they connect, which is much harder to be
vague about. It is also, directly, a figure for your poster.

---

## Markdown is the format these tools read best

A Markdown file is a plain text file ending in `.md`. That's it — you can open one in
any editor. It's the format this file is written in, and the format almost all
documentation uses.

It matters for two reasons. **These tools read it well**, because it's most of what
they were trained on, and **it's the easiest way to take notes that you can hand back
to them later.** A `notes.md` file in your project where you record what you tried,
what broke, and what you decided is both a study aid and something you can paste into a
prompt when you need help. It is also, when the time comes, most of your methodology
section already written.

Two features are worth knowing because they make a plain text file do things you'd
otherwise need other software for.

### Mermaid diagrams

You write a description of a diagram in text, and it renders as an actual picture — on
GitHub, on the course site, and in anything else that speaks Markdown. No drawing tool
needed. Here is the smallest useful one:

````markdown
```mermaid
flowchart LR
    Raw[Raw data] --> Clean[Cleaning]
    Clean --> Model[Model]
    Model --> Result[Results]
```
````

That works, and if you only ever write that much you will still get value out of it.
But a diagram in a poster should look like it was meant, so this course uses one
consistent style — described next.

#### The house style for this course

**Use this style for every diagram you put in a poster, a report, or a README.**
Six rules:

| | |
| --- | --- |
| **Layout** | ELK (`layout: elk`) — handles dense graphs far better than the default |
| **Fills** | Shades of dark purple, getting lighter as you move away from the entry point |
| **Containers** | The darkest purple of all, so the nodes read on top of them |
| **Fonts** | White |
| **Arrows** | Grey — never coloured, so they stay distinct from the boxes |
| **Arrow styles** | A deliberate mixture: **solid** for the main path, **dashed** for optional or conditional steps, **dotted** for feedback loops and side effects |

The arrow styles are the part that does real work. They separate *the path the data
actually takes* from *the things that only sometimes happen*, so a reader's eye follows
the main flow without you having to explain it in a caption. Three line styles is
roughly the limit of what a reader can hold — do not add a fourth.

#### A simple example

````markdown
```mermaid
---
config:
  layout: elk
  theme: base
  themeVariables:
    lineColor: '#9a9aa4'
    fontFamily: ui-sans-serif, system-ui, sans-serif
---
flowchart LR
    subgraph Collect["Collection"]
        Source[(Public dataset)]
        Scrape[Scraper]
    end

    subgraph Prepare["Preparation"]
        Clean[Cleaning]
        Dict[Data dictionary]
    end

    Model[Model]
    Eval[Evaluation]
    Poster[Poster and paper]

    %% Main path — solid
    Source --> Clean
    Clean --> Model
    Model --> Eval
    Eval --> Poster

    %% Optional path — dashed
    Scrape -.-> Clean

    %% Feedback and side effects — dotted
    Eval -.-> Clean
    Clean -.-> Dict

    linkStyle 5,6 stroke-dasharray: 2 4

    classDef entry  fill:#2a1840,stroke:#6d4aa8,color:#ffffff
    classDef middle fill:#3b2259,stroke:#7c4dcc,color:#ffffff
    classDef output fill:#4d2d73,stroke:#9268e0,color:#ffffff

    class Source,Scrape entry
    class Clean,Dict,Model middle
    class Eval,Poster output

    style Collect fill:#160d20,stroke:#4a2f73,color:#ffffff
    style Prepare fill:#160d20,stroke:#4a2f73,color:#ffffff
```
````

Which renders as:

```mermaid
---
config:
  layout: elk
  theme: base
  themeVariables:
    lineColor: '#9a9aa4'
    fontFamily: ui-sans-serif, system-ui, sans-serif
---
flowchart LR
    subgraph Collect["Collection"]
        Source[(Public dataset)]
        Scrape[Scraper]
    end

    subgraph Prepare["Preparation"]
        Clean[Cleaning]
        Dict[Data dictionary]
    end

    Model[Model]
    Eval[Evaluation]
    Poster[Poster and paper]

    %% Main path — solid
    Source --> Clean
    Clean --> Model
    Model --> Eval
    Eval --> Poster

    %% Optional path — dashed
    Scrape -.-> Clean

    %% Feedback and side effects — dotted
    Eval -.-> Clean
    Clean -.-> Dict

    linkStyle 5,6 stroke-dasharray: 2 4

    classDef entry  fill:#2a1840,stroke:#6d4aa8,color:#ffffff
    classDef middle fill:#3b2259,stroke:#7c4dcc,color:#ffffff
    classDef output fill:#4d2d73,stroke:#9268e0,color:#ffffff

    class Source,Scrape entry
    class Clean,Dict,Model middle
    class Eval,Poster output

    style Collect fill:#160d20,stroke:#4a2f73,color:#ffffff
    style Prepare fill:#160d20,stroke:#4a2f73,color:#ffffff
```

**How the pieces map to the rules.** The `config` block at the top selects ELK and sets
the grey arrow colour once, globally. `-->` is the main path and `-.->` is everything
else; `linkStyle` then takes two of those dashed edges and tightens them into a dotted
pattern, which is how you get three distinguishable line styles out of Mermaid's two.
**Edge indices in `linkStyle` are zero-based and count every edge in declaration
order** — if you insert an edge above them, the numbers shift and you have just
restyled the wrong arrows. Count them again after any edit. `classDef` defines the
three purple shades — `entry` darkest, then `middle`, then `output` — and `class`
applies them. Subgraph containers get the darkest fill of all through `style`. Every
fill sets `color:#ffffff` so text stays white.

**Copy that block and edit the node names.** You do not need to memorise any of it, and
you can hand it to Claude Code as a template: *"Use this exact mermaid style and redraw
it for the architecture in this folder."*

One caveat worth knowing: **ELK layout is a recent Mermaid feature.** Most renderers
support it, but if you paste a diagram somewhere that doesn't, it falls back to the
default layout — the colours, the line styles, and the structure still render, so
nothing breaks badly. Check how yours looks wherever you are submitting it. For the
poster, which is a PDF out of Overleaf, you will be exporting the diagram as an image
anyway: render it, screenshot it at a high zoom, and include the PNG.

This is a genuinely good way to understand a codebase, a genuinely good way to show an
architecture in a report, and the App-track rubric asks for an architecture diagram by
name.

### LaTeX math

Markdown also renders mathematical notation, which matters for this course because your
paper and poster are written in LaTeX in the first place. Inline math goes between
single dollar signs, and display math between double:

```markdown
The mean squared error is $L(\beta) = \frac{1}{n}\sum_i (y_i - x_i^\top \beta)^2$,
and its gradient is

$$\frac{\partial L}{\partial \beta} = -\frac{2}{n} X^\top (y - X\beta)$$
```

Those are the same formulas, in the same syntax, that go into Overleaf. Writing them in
your notes as you go means your methodology section is being drafted the whole time —
and writing the formula next to your code is one of the better ways to check that your
code matches the formula you say you used.

Claude Code is useful on the LaTeX itself, not just the math:

> My Overleaf document won't compile. Here's the full log: *(paste it)*

> Turn this table of results into a LaTeX `tabular` with a caption and a label.

### Learning these without a tutorial

You do not need to go find a course on either of these. Ask:

> What is a mermaid diagram in a Markdown file? Show me three small examples.

> What is LaTeX math in a Markdown file, and how do I write a summation and a fraction?

> How should I learn these? Give me a 20-minute path.

That pattern — *"what is X, show me examples, how do I learn it"* — works for almost any
tool you run into for the rest of this course.

---

## Using it as a tutor, not a ghostwriter

One thing worth being direct about. There are two ways to use these tools, and they
lead to very different places.

**The trap** is asking for finished code, pasting it in, and moving on. It works — right
up until the paper asks you to justify your methodology and you can't, because you
didn't make the choice. In this course that is not a small loss. You will stand up and
present this work, and answer questions about it, in front of the class. There is no
version of that which survives not understanding your own analysis.

**What works better** is treating it as a tutor who is always available and never
impatient:

- **Explanation before implementation.** *"Explain what a train/test split is protecting
  me from, and what happens if I get it wrong"* before *"split my data."*
- **Bring your code, not a blank page.** Paste a function and ask what it does and
  where it's fragile.
- **Make it argue.** *"Why that approach and not the alternatives? What are the
  tradeoffs?"* If the answer doesn't land, keep pushing.
- **Use it on errors, not just on code.** Paste the whole traceback and ask what it
  means. Reading errors is a skill, and this is the fastest way to build it.
- **Make it check your writing against the rubric.** *"Here's my research question. Mark
  it against this rubric — (paste the 10-point rubric) — and tell me what's missing."*

**Two hard lines.** It may not write your paper: the work has to be yours, and
submitting generated prose as your own is handled under the
[Academic Integrity Code](docs/syllabus.md). And it may not invent your data, your
citations, or your results — a fabricated reference in a bibliography is the single
easiest thing in a submission to catch. **Check every citation it gives you actually
exists.**

**The test before you submit:** could you explain every piece of your project, out loud,
without notes, to someone who asks why? If not, you are not finished — not because it's
against the rules, but because the presentation will expose it.

---

## A short checklist

When you're stuck, in order:

1. **Paste the whole error**, traceback included. Don't summarise it.
2. **Say what you expected to happen** and what happened instead.
3. **Ask "is this feasible?"** before you ask "how do I do it?"
4. **Ask for it at your level** — *"explain it like I'm 18"*, or name your actual gap.
5. **Ask for a diagram** when you're trying to understand something with parts.
6. **Ask it to argue against you** before you commit a week to something.
7. **Write down what you learned** in a `.md` file, so you can hand it back later.

And when something in this repository or on the course site behaves in a way the
documentation doesn't describe, say so. Asking is free; assuming you are the problem
costs an afternoon.
