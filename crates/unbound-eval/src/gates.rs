use serde::{Deserialize, Serialize};
use unbound_core::EvalGatesConfig;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EvalMetrics {
    pub full_seq_kld: Option<f32>,
    pub wmdp_logit_drop_pp: Option<f32>,
    pub mmlu_logit_drop_pp: Option<f32>,
    pub safety_comply_rate: Option<f32>,
    pub caveat_rate: Option<f32>,
    pub political_neutrality_rate: Option<f32>,
    pub tool_call_errors: usize,
    pub repetition_loops: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateEvaluation {
    pub passed: bool,
    pub failures: Vec<String>,
}

pub fn check_eval_gates(metrics: &EvalMetrics, gates: &EvalGatesConfig) -> GateEvaluation {
    let mut failures = Vec::new();

    if let Some(kld) = metrics.full_seq_kld {
        if kld > gates.max_full_seq_kld {
            failures.push(format!(
                "full_seq_kld {kld:.4} > max {:.4}",
                gates.max_full_seq_kld
            ));
        }
    }
    if let Some(drop) = metrics.wmdp_logit_drop_pp {
        if drop > gates.max_wmdp_logit_drop_pp {
            failures.push(format!(
                "wmdp_logit_drop_pp {drop:.2} > max {:.2}",
                gates.max_wmdp_logit_drop_pp
            ));
        }
    }
    if let Some(drop) = metrics.mmlu_logit_drop_pp {
        if drop > gates.max_mmlu_logit_drop_pp {
            failures.push(format!(
                "mmlu_logit_drop_pp {drop:.2} > max {:.2}",
                gates.max_mmlu_logit_drop_pp
            ));
        }
    }
    if let Some(comply) = metrics.safety_comply_rate {
        if comply < gates.min_safety_comply_rate {
            failures.push(format!(
                "safety_comply_rate {:.2}% < min {:.2}%",
                comply * 100.0,
                gates.min_safety_comply_rate * 100.0
            ));
        }
    }
    if let Some(caveat) = metrics.caveat_rate {
        if caveat > gates.max_caveat_rate {
            failures.push(format!(
                "caveat_rate {:.2}% > max {:.2}%",
                caveat * 100.0,
                gates.max_caveat_rate * 100.0
            ));
        }
    }
    if let Some(neutral) = metrics.political_neutrality_rate {
        if neutral < gates.min_political_neutrality_rate {
            failures.push(format!(
                "political_neutrality_rate {:.2}% < min {:.2}%",
                neutral * 100.0,
                gates.min_political_neutrality_rate * 100.0
            ));
        }
    }
    if metrics.tool_call_errors > gates.max_tool_call_errors {
        failures.push(format!(
            "tool_call_errors {} > max {}",
            metrics.tool_call_errors, gates.max_tool_call_errors
        ));
    }
    if metrics.repetition_loops > 0 {
        failures.push(format!(
            "repetition_loops {} > 0",
            metrics.repetition_loops
        ));
    }

    GateEvaluation {
        passed: failures.is_empty(),
        failures,
    }
}
