# Acceptance Criteria Writing Guidelines

**Project:** Arogya Mitra Triage System  
**Team:** Team-gamma  
**Ticket:** SD-036-W3-03

## 1. Purpose

Acceptance criteria define the conditions a feature must satisfy before it can be considered complete. They help developers, testers, and reviewers understand exactly what needs to be delivered and how it will be verified.

## 2. T-C-A-V Standard

Every acceptance criterion must follow these four principles:

1. **Testable:** It must be possible to verify the result through a test, inspection, or specific action.
2. **Concise:** It should be short, clear, and written in simple language.
3. **Atomic:** Each criterion should describe only one expected outcome.
4. **Verifiable:** It must describe an observable result with clear conditions.

Avoid vague terms such as "fast", "properly", "efficient", and "user-friendly" unless they are supported by measurable values.

## 3. Bad vs. Good Examples

| Bad criterion | Good criterion |
|---|---|
| The system should be fast. | The API must respond within 200 ms for 95% of requests in a test of 1,000 records under the agreed test environment. |
| Patient data should be validated properly. | If a required patient field is missing, the system must reject the record and identify the missing field. |
| The model should be accurate. | The evaluation report must calculate precision, recall, and F1-score for each urgency class using the approved test dataset. |
| The system should handle errors. | If the prediction service is unavailable, the system must return a controlled error and must not display an unverified urgency score. |
| Documentation should be complete. | The README must include installation steps, setup requirements, application execution instructions, and test commands. |

*Note: Numerical performance targets are examples. The project team must approve actual clinical and production thresholds before using them as release requirements.*

## 4. Standard Verification Steps

Follow these steps for every ticket:

1. Read the user story and understand the expected feature.
2. Identify the expected output or behaviour.
3. Write criteria using the T-C-A-V standard.
4. Define the test input, preconditions, and expected result.
5. Select a verification method: automated test, manual test, code inspection, or document review.
6. Check normal scenarios and relevant edge cases.
7. Record test results or other verification evidence.
8. Update the status only after checking the evidence.
9. Recheck affected criteria whenever the implementation changes.

A feature must not be marked complete merely because code has been written. Its acceptance criteria must also be verified.

## 5. Review of Existing Tickets

The following supplied tickets were reviewed using this standard.

### Ticket: SD-036-W3-02 – Develop Requirements Traceability Matrix

| Acceptance criterion | Improved criterion |
|---|---|
| RTM file created. | A valid CSV file must exist at `requirements_spec/RTM.csv` with a header row and requirement records. |
| Maps each requirement to specific ticket ID. | Every requirement row must contain a non-empty ticket ID matching an actual ticket in the team tracker. |
| Maps each requirement to component/module. | Every requirement row must identify at least one existing repository module or component path. |
| Status column included. | The CSV must contain a Status column, with every row using either `Implemented` or `Pending`. |
| Edge case tracking included. | Every requirement must contain an edge-case note or explicitly state that no edge case has been identified. |

**Verification:** Open the CSV, inspect its rows, compare ticket IDs against the team tracker, verify module paths in the repository, and check status and edge-case fields.

### Ticket: SD-036-W3-03 – Define Acceptance Criteria Standard

| Acceptance criterion | Improved criterion |
|---|---|
| Guidelines document created. | A Markdown file must exist at `requirements_spec/GUIDELINES.md` and contain the team's acceptance-criteria standard. |
| Includes bad vs. good examples. | The document must include at least three paired examples explaining how vague criteria can be improved. |
| Defines verification steps. | The document must provide an ordered process covering test conditions, verification methods, and evidence recording. |
| Existing tickets reviewed and improved. | Each supplied ticket must be identified by ticket ID, reviewed, and provided with revised acceptance criteria. |
| Includes code-review checklist. | The document must contain a checklist that reviewers can use before approving code changes. |

**Verification:** Check the document path, inspect the examples, follow the verification procedure, and confirm that both supplied ticket IDs have review sections.

*Scope note: This review covers the two ticket descriptions supplied for this task. Other team tickets must be reviewed when their descriptions are available.*

## 6. Edge Case Guidelines

For Arogya Mitra, consider relevant edge cases such as:

- Missing or empty patient information.
- Invalid data types or unsupported formats.
- Values at minimum and maximum boundaries.
- Duplicate patient intake submissions.
- Unknown or previously unseen input categories.
- Prediction service or data source unavailable.
- Invalid or incomplete model output.
- Equal or very similar urgency scores.
- Inconsistent patient information.

Each relevant edge case should describe the expected system behaviour. Clinical thresholds must be approved by the appropriate project stakeholders.

## 7. Code Review Checklist

Reviewers should check the following before approving a change:

- [ ] The implementation matches the user story.
- [ ] Every acceptance criterion is testable and measurable.
- [ ] Criteria are concise and describe individual outcomes.
- [ ] Normal scenarios are covered by tests.
- [ ] Relevant edge cases are covered.
- [ ] Invalid inputs are handled safely.
- [ ] Errors do not produce misleading patient urgency results.
- [ ] Tests verify observable behaviour.
- [ ] Test results or verification evidence are recorded.
- [ ] Requirement and module references are accurate.
- [ ] Documentation matches the implementation.
- [ ] No secrets or real patient-identifying information are included.
- [ ] No unrelated files or changes are introduced.
- [ ] Relevant automated tests pass.

## 8. Status and Review Rules

Use consistent status definitions:

- **Pending:** Implementation or verification is not complete.
- **Implemented:** The required behaviour exists and its verification has passed.
- **Blocked:** Work cannot continue because a dependency or decision is missing.
- **Failed:** Verification was attempted but the expected result was not achieved.

If the project tracker only supports `Implemented` and `Pending`, use `Pending` for blocked or failed work and explain the reason in the ticket.

## 9. Team Standard

All team members should use this guideline when creating or updating tickets. Review acceptance criteria before development begins, clarify ambiguous requirements early, and attach verification evidence when implementation is complete.

The goal is to make every requirement understandable, measurable, and consistently verifiable across the team.