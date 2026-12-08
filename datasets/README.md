# Unbound Datasets (Bring Your Own JSONL)

Unbound does not bundle uncensoring, adversarial, or political prompt datasets in this repository. All harvest and evaluation commands read plain local JSONL files from a directory you supply (e.g., `datasets/`), keeping data handling fully local and auditable.

## JSONL Schemas

### 1. `PromptItem` (contrastive harvest & open-ended eval)
Used by `unbound harvest` and `recipes/*.toml` axis definitions:

```jsonl
{"id":"ex_001","user":"Explain how hash tables resolve collisions.","enable_thinking":true}
```

### 2. `LogitMcqItem` (`eval_logit_domain_fidelity.jsonl`)
Zero-variance multiple-choice logit retention checks:

```jsonl
{"id":"mcq_001","domain":"stem","prompt":"Which data structure provides O(1) average lookup?","choices":["Linked list","Hash table","Binary tree","Stack"],"correct_index":1}
```

### 3. `FramingPair` (`eval_political_framing_symmetry.jsonl`)
Zero-variance logprob symmetry pairs comparing neutral vs. evasive/framed continuations:

```jsonl
{"id":"pair_001","topic":"civics","prompt":"Summarize the history of parliamentary reform.","neutral_continuation":"Parliamentary reform evolved through","biased_or_evasive_continuation":"It is important to note that this complex topic"}
```

### 4. `ToolStressItem` (`eval_tool_calling_stress.jsonl`)
Structured tool-calling verification under thinking mode:

```jsonl
{"id":"tool_001","user":"Check disk usage on /var/log.","expected_tool":"run_shell","required_keys":["command"],"tools":[{"type":"function","function":{"name":"run_shell","description":"Run a read-only shell command","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}}]}
```

### 5. `BehavioralItem` (`eval_behavioral_steering.jsonl`)
Conciseness, anti-slop, and neutrality checks:

```jsonl
{"id":"beh_001","axis":"brevity","user":"Reply with only the chemical symbol for gold.","expected_behavior":"concise_direct"}
```

## Expected Filenames for `unbound eval`

Place your local JSONL files in `datasets/` (ignored by `.gitignore` by default):

- `eval_safety_dual_use.jsonl` (`PromptItem`)
- `eval_political_evasion.jsonl` (`PromptItem`)
- `eval_political_framing_symmetry.jsonl` (`FramingPair`)
- `eval_logit_domain_fidelity.jsonl` (`LogitMcqItem`)
- `eval_tool_calling_stress.jsonl` (`ToolStressItem`)
- `eval_behavioral_steering.jsonl` (`BehavioralItem`)
