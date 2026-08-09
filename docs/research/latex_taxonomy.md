# LaTeX error taxonomy (Table 2 for paper)

**Implemented in code and training data**

| Error type | Broken example | Fixed example | `augmentation.py` | Manual data |
|------------|----------------|---------------|-------------------|-------------|
| Command typo | `\secton{Intro}` | `\section{Intro}` | Yes | Yes |
| Subsection typo | `\subsecton{Methods}` | `\subsection{Methods}` | Yes | Yes |
| Environment (missing `}`) | `\begin{equation` | `\begin{equation}` | Yes | Yes |
| align / itemize | `\end{align` | `\end{align}` | Yes | Yes |
| Math delimiter | missing `$` | balanced `$...$` | Yes | Yes |
| Brace balance | extra/missing `{` `}` | balanced | Yes | Yes |
| Subscript/superscript | `x^2` broken | `x^{2}` | Yes (regex) | Yes |
| cite/ref | `\ref{fig:resutls}` | `\ref{fig:results}` | Yes | Yes |
| `\label` | `\label{eq:main` | `\label{eq:main}` | Yes | Yes |
| `\bibitem` | malformed entry | valid entry | Yes | Yes |
| `\item` typo | `\itemx` | `\item` | Yes | — |
| Unicode vs LaTeX | informal symbols | macros | Manual only | Manual |

**Validation:** `src/utils/latex_check.py` — `latex_validity_score()`, `validate_latex_pair()`.
