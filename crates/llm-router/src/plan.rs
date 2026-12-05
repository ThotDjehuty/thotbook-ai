//! Which models may run now: every local model sized against what the host
//! can give, the best tool-capable one first, then as many others as still
//! fit — those run side by side.

use serde::Serialize;

use crate::memory::HostMemory;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    /// Ollama (llama.cpp, GGUF): Llama, Phi, Granite, Mistral, Gemma, Qwen…
    Ollama,
    /// AmentI: thotbook-ai's own llm-serve (candle), with the learnt corpus.
    Amenti,
}

#[derive(Debug, Clone, Serialize)]
pub struct Model {
    pub id: String,
    pub backend: Backend,
    pub family: String,
    pub license: String,
    pub tools: bool,
    pub quality: u8,
    /// Estimated resident size once loaded, bytes.
    pub estimate: u64,
    /// Measured resident size when loaded now (Ollama `/api/ps`, process RSS).
    pub loaded: Option<u64>,
    /// Hosted ("-cloud") models never count: they are not free of egress.
    pub local: bool,
    /// The router can unload it (Ollama). AmentI runs on its own: when it is
    /// up, its memory is simply not available.
    pub managed: bool,
}

impl Model {
    pub fn need(&self) -> u64 {
        self.loaded.unwrap_or(self.estimate)
    }
    pub fn score(&self) -> u32 {
        self.quality as u32 + if self.tools { 15 } else { 0 }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Plan {
    pub memory: HostMemory,
    pub reserve: u64,
    /// What our models may use in total: available + what they already hold − reserve.
    pub budget: u64,
    /// Models that may be resident together, best first.
    pub selected: Vec<String>,
    pub models: Vec<Model>,
}

impl Plan {
    pub fn get(&self, id: &str) -> Option<&Model> {
        self.models.iter().find(|m| m.id == id)
    }
    pub fn fits_alone(&self, m: &Model) -> bool {
        m.local && ((!m.managed && m.loaded.is_some()) || m.need() <= self.budget)
    }
}

pub fn make_plan(mut models: Vec<Model>, memory: HostMemory, reserve: u64, max_models: usize) -> Plan {
    // What the router could free by unloading its own models counts as available.
    let ours: u64 = models.iter().filter(|m| m.managed).filter_map(|m| m.loaded).sum();
    // Under kernel memory pressure only what is already resident may stay.
    let budget = if memory.under_pressure() { ours } else { (memory.available + ours).saturating_sub(reserve) };
    models.sort_by(|a, b| b.score().cmp(&a.score()).then(a.need().cmp(&b.need())));
    let mut selected = Vec::new();
    let mut used = 0u64;
    // The best tool-capable model first: an agent cannot work without one.
    if let Some(m) = models.iter().find(|m| m.local && m.managed && m.tools && m.need() <= budget) {
        selected.push(m.id.clone());
        used += m.need();
    }
    for m in models.iter().filter(|m| m.local && m.managed) {
        if selected.len() >= max_models {
            break;
        }
        if !selected.contains(&m.id) && used + m.need() <= budget {
            selected.push(m.id.clone());
            used += m.need();
        }
    }
    // A running model the router does not manage is already paid for.
    for m in models.iter().filter(|m| m.local && !m.managed && m.loaded.is_some()) {
        selected.push(m.id.clone());
    }
    Plan { memory, reserve, budget, selected, models }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;

    fn m(id: &str, tools: bool, quality: u8, est: u64) -> Model {
        Model { id: id.into(), backend: Backend::Ollama, family: id.into(), license: "x".into(), tools, quality, estimate: est, loaded: None, local: true, managed: true }
    }

    #[test]
    fn never_exceeds_the_budget() {
        let models = vec![m("big", true, 80, 6 * GB), m("mid", true, 60, 3 * GB), m("small", true, 50, 2 * GB), m("tiny", false, 30, GB)];
        let p = make_plan(models, HostMemory { total: 32 * GB, available: 7 * GB, pressure: 1 }, 2 * GB, 8);
        let used: u64 = p.selected.iter().map(|id| p.get(id).unwrap().need()).sum();
        assert!(used <= p.budget, "{used} > {}", p.budget);
        assert_eq!(p.selected[0], "mid", "the best tool model that fits comes first");
        assert!(p.selected.len() >= 2, "several in parallel when they fit");
    }

    #[test]
    fn loaded_models_count_as_available() {
        let mut a = m("a", true, 60, 4 * GB);
        a.loaded = Some(4 * GB);
        let p = make_plan(vec![a, m("b", true, 50, 2 * GB)], HostMemory { total: 16 * GB, available: 3 * GB, pressure: 1 }, GB, 4);
        assert_eq!(p.budget, 6 * GB);
        assert_eq!(p.selected, vec!["a", "b"]);
    }

    #[test]
    fn hosted_models_are_never_selected() {
        let mut c = m("devstral-2:123b-cloud", true, 99, 0);
        c.local = false;
        let p = make_plan(vec![c, m("local", true, 10, GB)], HostMemory { total: 16 * GB, available: 8 * GB, pressure: 1 }, GB, 4);
        assert_eq!(p.selected, vec!["local"]);
    }

    #[test]
    fn an_unmanaged_running_model_is_not_counted_twice() {
        let mut amenti = m("amenti", false, 20, 3 * GB);
        amenti.backend = Backend::Amenti;
        amenti.managed = false;
        amenti.loaded = Some(3 * GB);
        let p = make_plan(vec![amenti, m("a", true, 60, 4 * GB)], HostMemory { total: 16 * GB, available: 5 * GB, pressure: 1 }, GB, 4);
        assert_eq!(p.budget, 4 * GB, "AmentI's memory is already gone from `available`");
        assert_eq!(p.selected, vec!["a", "amenti"]);
    }

    #[test]
    fn pressure_freezes_the_plan_to_what_is_resident() {
        let mut a = m("a", true, 60, 3 * GB);
        a.loaded = Some(3 * GB);
        let p = make_plan(vec![a, m("b", true, 50, GB)], HostMemory { total: 16 * GB, available: 9 * GB, pressure: 2 }, GB, 4);
        assert_eq!(p.selected, vec!["a"], "no new model under memory pressure");
    }

    #[test]
    fn nothing_fits_means_nothing_selected() {
        let p = make_plan(vec![m("x", true, 50, 9 * GB)], HostMemory { total: 16 * GB, available: 4 * GB, pressure: 1 }, 2 * GB, 4);
        assert!(p.selected.is_empty());
    }
}
