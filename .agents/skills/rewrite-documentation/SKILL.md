---
name: rewrite-documentation
description: Reconstructs code semantics and rewrites requested documentation and comments from first principles. Use when documentation in specified files, changes, or another user-defined scope needs a substantive rewrite rather than a light review.
disable-model-invocation: true
---

# Rewrite Documentation

Rewrite documentation and comments in the scope requested by the user. Treat the existing prose as a disposable draft: recover the intended semantics from the code, then write the clearest documentation for those semantics.

## Scope

1. Follow the user's requested scope exactly. It may be one or more files, directories, symbols, commits, diffs, or categories of working-tree changes.
2. Do not require a file to have Git changes when the user names it directly. Inspect and rewrite the relevant existing documentation in that file.
3. Resolve Git-based scopes precisely. Use `git diff --name-only` and `git diff` for unstaged changes, `git diff --cached --name-only` and `git diff --cached` for staged changes, and both sets of commands for all local tracked changes. When the scope includes untracked files, also use `git ls-files --others --exclude-standard`, because untracked files do not appear in either diff. Use the user-specified revisions with `git diff` for a commit or revision range.
4. For a change-based scope, rewrite documentation and comments added or modified by those changes. Also update nearby comments that describe changed code and are now incomplete, misleading, or poorly structured.
5. If the requested scope is ambiguous and cannot be inferred reliably, ask the user to clarify it before editing.
6. Do not alter program behavior, stage files, or edit outside the requested scope.
7. Preserve operational and legal comments verbatim unless the user explicitly asks to modify that category. These include licenses and copyright notices, generated-file notices, code-generation markers, formatter controls, linter and static-analysis suppressions, include-management pragmas, Doxygen grouping directives, documentation-test directives, and other comments consumed by tools. If a comment may be machine-readable, investigate it and preserve it when uncertain.
8. Do not edit generated output directly unless the user explicitly requests it. Prefer changing the source template or generator when that source is in scope; otherwise explain the constraint before editing.

## Reconstruct the semantics

Before writing, understand the code independently of its current comments:

1. Read the full declaration and implementation, not only the changed lines.
2. Inspect relevant callers, tests, data structures, and related abstractions.
3. Determine the entity's purpose, the problem it solves, its high-level strategy, and its place in the surrounding design.
4. Identify observable behavior and important constraints involving ownership, lifetime, state transitions, concurrency, errors, and performance.
5. Verify every claimed invariant and assumption against the implementation. Do not preserve a claim merely because the old comment states it.

## Rewrite from first principles

- Replace weak prose instead of polishing it sentence by sentence. Do not settle for synonym changes, local grammar fixes, or line wrapping.
- Organize documentation for a human reader encountering the abstraction for the first time.
- Make `@brief` identify what the documented entity is or does. Put motivation and implementation strategy in the body.
- When context is needed, present information in this order: what the entity is, why it exists, its high-level strategy, and externally relevant behavior or constraints.
- For API documentation, describe the observable contract. Cover relevant parameters and template parameters, accepted values and units, return values, errors, side effects, ownership, lifetime, nullability, preconditions, postconditions, thread safety, and performance guarantees. Keep documented names synchronized with the declaration, and omit categories that do not add useful information.
- For implementation comments, explain non-obvious algorithms, invariants, state transitions, design choices, and performance tradeoffs. Do not restate individual statements or control flow that the code already expresses clearly.
- Prefer concrete, domain-specific language. Remove or define unexplained jargon, compressed phrases, vague references, and generated-sounding abstractions.
- Explain intent and non-obvious design decisions. Avoid narrating code that is already self-explanatory.
- Delete comments that add no information. Add missing explanation when the changed code cannot be understood without it.
- Omit private mechanics from API documentation unless they clarify observable behavior or a necessary invariant.
- Keep the result concise, but do not sacrifice the context needed to understand why the code exists and how its design works.

For every in-scope prose comment, decide afresh whether it should be rewritten, replaced with a different explanation, or removed. Preserve verified facts, required documentation structure, and operational directives, not the original prose wording or organization.

## Verification

Read the rewritten documentation alongside the code and relevant call sites. Confirm that it is technically accurate, self-contained at the appropriate level, and materially clearer than the original. Check structured documentation against the declaration so parameter names, return behavior, errors, and cross-references remain valid.

Review the final diff to ensure all edits are documentation-only, preserve operational comments, and stay within the requested scope. Apply the repository's required formatter, preferring changed-line or range formatting when available. If whole-file formatting introduces unrelated changes, do not retain that churn.

Run the narrowest checks that can validate the edits, such as configured formatting, Markdown linting, Doxygen validation, or a documentation build. Run targeted tests when comments feed doctests, code generation, preprocessing, or other tooling; do not run an unrelated broad test suite solely for prose-only changes.
