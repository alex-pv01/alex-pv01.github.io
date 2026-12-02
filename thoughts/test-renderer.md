---
title: Test 1: everything the renderer supports
date: 2026-12-02
tags: [test, maths, layout]
---

<p class="frst">This is a test post. Each paragraph says what it checks, so a broken one is easy to spot. This first paragraph checks the drop cap on its first letter, and it is long enough to wrap over several lines of the text column, so the cap has text beside it.</p>

## Text

A line with **bold**, *italic*, ***both***, ~~struck~~, `inline code` and a [link](https://example.org).
This second line follows a single line break, which the renderer keeps (`breaks: true`).

Colour highlights: <span style="color: var(--highlight-first);">first (plant)</span>, <span style="color: var(--highlight-second);">second (fire)</span>, <span style="color: var(--highlight-third);">third (water)</span>.

Unicode and accents: Àlex, Ålborg, æøå, col·lecció, ç, ñ, ∩, ∪, →, ≈, ∞. A long word, to test wrapping: forskningsassistentstillingsansøgningsfristerne. An unbroken URL: https://example.org/a/very/long/path/that/does/not/break/anywhere/because/it/has/no/spaces/at/all/and/keeps/going

<p class="note">A margin note. On wide screens it floats in the right margin; under 1200 px it becomes an inline note.</p>

A paragraph right after the margin note, to check that the note sits beside it.

<p class="note">A second note straight after the first, to see whether two notes stack or overlap.</p>
<p class="note">A third, long note. Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat.</p>

A short paragraph, shorter than the notes beside it, so the notes run past it into the next section.

### Lists

- An item
- An item with a nested list
  - nested once
    - nested twice
- An item with `code` and $x^2$

1. First
2. Second
3. Third, followed by a list that starts at 7:

7. Seventh
8. Eighth

- [x] A finished task (GitHub task list)
- [ ] An open task

### Quotes and rules

> A blockquote with **bold** and $\alpha$ inside.
>
> > A nested quote.

A horizontal rule follows.

---

## Maths

Inline, in the middle of a sentence: $d(x,y) = \operatorname{arcosh}\left(1 + \frac{2\|x-y\|^2}{(1-\|x\|^2)(1-\|y\|^2)}\right)$, then the sentence goes on.

Underscores inside inline maths, which Markdown can mistake for italics: $x_i + y_j = z_{ij}$ and $a_1 b_1 + a_2 b_2$.

Asterisks inside maths, which Markdown can mistake for bold: $a * b * c$, $f^*$ and $g^*$.

Display maths with double dollars:

$$
\sum_{n=1}^{\infty} \frac{1}{n^2} = \frac{\pi^2}{6}
$$

A numbered equation, referenced below:

\begin{equation}
\langle x, y \rangle_{\mathcal{L}} = -x_0 y_0 + \sum_{i=1}^{n} x_i y_i
\label{eq:lorentz}
\end{equation}

Equation \eqref{eq:lorentz} should show its number in brackets, and clicking it should jump to the equation.

A multi-line alignment, which needs `\\` (Markdown may eat one of the two backslashes):

$$
\begin{aligned}
f(x) &= (x+1)^2 \\
     &= x^2 + 2x + 1
\end{aligned}
$$

A matrix, also with `\\`:

$$
A = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}
$$

Sets with braces, which Markdown may also unescape: $\{x \in \mathbb{R} : x > 0\}$.

A very wide equation, to check horizontal scrolling on narrow screens:

$$
F(x) = a_0 + a_1 x + a_2 x^2 + a_3 x^3 + a_4 x^4 + a_5 x^5 + a_6 x^6 + a_7 x^7 + a_8 x^8 + a_9 x^9 + a_{10} x^{10} + a_{11} x^{11} + a_{12} x^{12} + a_{13} x^{13}
$$

Dollar signs that are not maths: the first book cost $5 and the second one $10.

Broken TeX, to see how an error shows: $\frac{1}{2$.

## Code

```python
def mobius_add(x, y, c=1.0):
    # Möbius addition in the Poincaré ball
    xy = (x * y).sum(-1, keepdim=True)
    x2 = (x * x).sum(-1, keepdim=True)
    y2 = (y * y).sum(-1, keepdim=True)
    num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    return num / (1 + 2 * c * xy + c ** 2 * x2 * y2)
```

A single line of code wider than the column:

```js
const aVeryLongLineOfCode = someFunction(argumentNumberOne, argumentNumberTwo, argumentNumberThree, argumentNumberFour, argumentNumberFive);
```

Maths inside code must stay as written: `$x_i$` and

```
$$ \sum_i x_i $$
```

## Tables and figures

A table wider than the column:

| Backbone | Parameters | Patch size | Resolution | Training data | Objective | Linear probe | k-NN | Notes |
| --- | ---: | :---: | ---: | --- | --- | ---: | ---: | --- |
| Model A | 86 M | 16 | 224 | Dataset one | Contrastive | 81.2 | 78.0 | A long note in the last column that should wrap |
| Model B | 304 M | 14 | 518 | Dataset two | Self-distillation | 86.3 | 83.5 | |
| Model C | 1.1 B | 14 | 518 | Dataset three | Masked modelling | 87.1 | 84.9 | $x_i$ in a cell |

A figure with a caption:

<figure>
<img src="assets/test-figure.svg" alt="Three circles in the site colours">
<figcaption>Figure 1. A caption with maths, $\mathbb{H}^2$, and a <a href="https://example.org">link</a>.</figcaption>
</figure>

A wide raster image, written in Markdown:

![A gradient from fire to water, 2400 px wide](assets/test-wide.png)

An image that does not exist: ![This image does not exist](assets/missing.png)

## Other HTML

<details>
<summary>A collapsible block</summary>

Hidden text with maths, $e^{i\pi} + 1 = 0$, and **bold**.

</details>

Footnote syntax, which marked does not support out of the box[^1].

[^1]: The footnote text.

### A heading long enough to wrap onto a second line in the table of contents on the left

The last paragraph.
