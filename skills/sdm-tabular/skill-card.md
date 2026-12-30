## Description: <br>
Ask kumo-tabular a question about rows of one table: classification or regression over labelled rows and rows to score, with no relationships and no time windows. Explain feature contributions with external SHAP analysis and explicit validation checks. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 <br>
## Use Case: <br>
Developers and data scientists use this skill with coding agents to write Python that asks NVIDIA's kumo-tabular structured-data foundation model to classify or regress rows of a single table through the structured-data-models client, without training a model. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Optional] <br>
**Credential Type(s):** [API key] <br>  

SHAP analysis additionally needs the optional `shap` and `matplotlib` packages and runs repeated model inference. It does not require native gradient support. <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. See skill body for more details. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. SHAP guidance requires reference and output selection, bounded inference authorization, row alignment, reconstruction and stability checks. Attributions are not causal effects or business interventions; simulated tests are not live model validation. <br>

## Reference(s): <br>
- [references/pql.md](references/pql.md) <br>
- [references/shap.md](references/shap.md) <br>
- [references/in-process.md](references/in-process.md) <br>


## Skill Output: <br>
**Output Type(s):** [Code, Analysis] <br>
**Output Format:** [Markdown with inline Python code blocks] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [None] <br>

## Skill Version(s): <br>
2.1.0rc1 (source: CHANGELOG, Unreleased; release candidate, not yet tagged) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
