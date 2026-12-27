/* ==========================================================================
   Dipkamal Bhusal — Single Source of Truth for All Publications (2021–2026)
   Edit this array once to update both index.html (selected: true) and
   publications.html (complete filterable archive).
   ========================================================================== */

window.PUBLICATIONS = [
  {
    selected: true,
    year: "2026",
    venue: "CVPR 2026",
    topics: ["Explainability", "Mentored"],
    title: "H-Sets: Hessian-Guided Discovery of Set-Level Feature Interactions in Image Classifiers",
    authors: "A. Mehrotra, Dipkamal Bhusal*, M. Clifford, N. Rastogi",
    question: "How do groups of visual features collaborate inside a classifier, rather than acting alone?",
    insight: "Combines pixel-level Hessian computations with SAM spatial priors to attribute higher-order feature interactions while satisfying core attribution axioms—producing sparser, more faithful saliency maps.",
    role: "Mentorship & Equal Contribution",
    paper: null,
    code: null,
    bibtex: `@inproceedings{mehrotra2026hsets,
  title={H-Sets: Hessian-Guided Discovery of Set-Level Feature Interactions in Image Classifiers},
  author={Mehrotra, Ayushi and Bhusal, Dipkamal and Clifford, Michael and Rastogi, Nidhi},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2026}
}`
  },
  {
    selected: true,
    year: "2025",
    venue: "NeurIPS 2025",
    topics: ["Explainability"],
    title: "FACE: Faithful Automatic Concept Extraction",
    authors: "Dipkamal Bhusal, M. Clifford, S. Rampazzi, N. Rastogi",
    question: "When an AI explains itself using visual concepts, are those concepts actually driving its decision?",
    insight: "Augments Non-negative Matrix Factorization with KL-divergence classifier supervision during concept discovery, enforcing predictive consistency between original and concept-based outputs.",
    role: "First Author",
    paper: "https://arxiv.org/pdf/2510.11675",
    code: "https://github.com/dipkamal/FACE",
    bibtex: `@inproceedings{bhusal2025face,
  title={FACE: Faithful Automatic Concept Extraction},
  author={Bhusal, Dipkamal and Clifford, Michael and Rampazzi, Sara and Rastogi, Nidhi},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2025}
}`
  },
  {
    selected: false,
    year: "2025",
    venue: "ACM Computing Surveys",
    topics: ["Robustness"],
    title: "Adversarial Patterns: Building Robust Android Malware Classifiers",
    authors: "Dipkamal Bhusal, N. Rastogi",
    question: "Why do ML malware detectors break under real-world evasion, and what makes them resilient?",
    insight: "Comprehensive synthesis of adversarial threat models, feature-space attacks, and principled defenses for building trustworthy Android malware classifiers.",
    role: "First Author",
    paper: "https://dl.acm.org/doi/full/10.1145/3717607",
    code: null,
    bibtex: `@article{bhusal2025adversarial,
  title={Adversarial Patterns: Building Robust Android Malware Classifiers},
  author={Bhusal, Dipkamal and Rastogi, Nidhi},
  journal={ACM Computing Surveys},
  year={2025}
}`
  },
  {
    selected: true,
    year: "2024",
    venue: "NeurIPS 2024",
    topics: ["LLM Security"],
    title: "CTIBench: A Benchmark for Evaluating LLMs in Cyber Threat Intelligence",
    authors: "MT. Alam, Dipkamal Bhusal, L. Nguyen, N. Rastogi",
    question: "Can LLMs genuinely reason through cyber threat intelligence without hallucinating critical facts?",
    insight: "Introduces a grounded, knowledge-intensive evaluation suite measuring accuracy and reasoning across real-world CTI tasks.",
    role: "Equal Contribution",
    paper: "https://proceedings.neurips.cc/paper_files/paper/2024/file/5acd3c628aa1819fbf07c39ef73e7285-Paper-Datasets_and_Benchmarks_Track.pdf",
    code: "https://github.com/aiforsec/cti-bench",
    bibtex: `@inproceedings{alam2024ctibench,
  title={CTIBench: A Benchmark for Evaluating LLMs in Cyber Threat Intelligence},
  author={Alam, Md Tanvirul and Bhusal, Dipkamal and Nguyen, Le and Rastogi, Nidhi},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2024}
}`
  },
  {
    selected: true,
    year: "2024",
    venue: "ACSAC 2024",
    topics: ["LLM Security"],
    title: "SECURE: Benchmarking Generative Large Language Models for Cybersecurity Advisory",
    authors: "Dipkamal Bhusal, MT. Alam, L. Nguyen, A. Mahara, Z. Lightcap, R. Frazier, R. Fieblinger, GL. Torales, BA. Blakely, N. Rastogi",
    question: "How truthful and reliable are generative LLMs when security analysts rely on them for guidance?",
    insight: "Establishes six practical cybersecurity advisory tasks testing extraction, understanding, and reasoning—exposing subtle hallucination failure modes.",
    role: "First Author",
    paper: "https://arxiv.org/pdf/2405.20441",
    code: "https://github.com/aiforsec/SECURE",
    bibtex: `@inproceedings{bhusal2024secure,
  title={SECURE: Benchmarking Generative Large Language Models for Cybersecurity Advisory},
  author={Bhusal, Dipkamal and Alam, Md Tanvirul and Nguyen, Le and Mahara, Ashim and Lightcap, Zachary and Frazier, Rodney and Fieblinger, Romy and Torales, Grace L. and Blakely, Benjamin A. and Rastogi, Nidhi},
  booktitle={Annual Computer Security Applications Conference (ACSAC)},
  year={2024}
}`
  },
  {
    selected: true,
    year: "2024",
    venue: "IEEE EuroS&P 2024",
    topics: ["Robustness", "Explainability"],
    title: "PASA: Attack-Agnostic Unsupervised Adversarial Detection using Prediction & Attribution Sensitivity Analysis",
    authors: "Dipkamal Bhusal, MT. Alam, MK. Veerabhadran, M. Clifford, S. Rampazzi, N. Rastogi",
    question: "Can we catch adversarial inputs without ever knowing what attack we're facing?",
    insight: "Combines two test statistics—prediction stability and feature-attribution sensitivity—calibrated solely on benign data to flag adversarial perturbations.",
    role: "First Author",
    paper: "https://arxiv.org/pdf/2404.10789",
    code: "https://github.com/dipkamal/PASA",
    bibtex: `@inproceedings{bhusal2024pasa,
  title={PASA: Attack Agnostic Unsupervised Adversarial Detection using Prediction \\& Attribution Sensitivity Analysis},
  author={Bhusal, Dipkamal and Alam, Md Tanvirul and Veerabhadran, Monish Kumar and Clifford, Michael and Rampazzi, Sara and Rastogi, Nidhi},
  booktitle={9th IEEE European Symposium on Security and Privacy (EuroS\\&P)},
  year={2024}
}`
  },
  {
    selected: false,
    year: "2023",
    venue: "ARES 2023",
    topics: ["Explainability", "Robustness"],
    title: "SoK: Modeling Explainability in Security Analytics for Interpretability, Trustworthiness, and Usability",
    authors: "Dipkamal Bhusal, R. Shin, AA. Shewale, MKM. Veerabhadran, M. Clifford, S. Rampazzi, N. Rastogi",
    question: "Do popular explainability tools actually hold up in high-stakes security pipelines?",
    insight: "Evaluates explanation methods across log anomaly detection, malware prediction, and adversarial images—uncovering critical reliability gaps.",
    role: "First Author",
    paper: "https://arxiv.org/pdf/2210.17376",
    code: "https://github.com/dipkamal/XAI_for_Security_ARES23",
    bibtex: `@inproceedings{bhusal2023sok,
  title={SoK: Modeling Explainability in Security Analytics for Interpretability, Trustworthiness, and Usability},
  author={Bhusal, Dipkamal and Shin, Rosalyn and Shewale, Ajay Ashok and Veerabhadran, Monish Kumar Manikya and Clifford, Michael and Rampazzi, Sara and Rastogi, Nidhi},
  booktitle={18th International Conference on Availability, Reliability and Security (ARES)},
  year={2023}
}`
  },
  {
    selected: false,
    year: "2026",
    venue: "Under Review",
    topics: ["Explainability"],
    title: "Naming the Concepts Classifiers Rely On: Language-Anchored Decomposition for Faithful Explanation",
    authors: "AH. Akash, Dipkamal Bhusal, S. Jones, DA. Adjeroh, B. Bhattarai, PK. Gyawali",
    question: "How can we attach faithful natural-language names to internal classifier concepts?",
    insight: "Anchors concept decomposition in natural language while preserving predictive alignment with the underlying classifier.",
    role: "Co-author",
    paper: null,
    code: null,
    bibtex: null
  },
  {
    selected: false,
    year: "2026",
    venue: "Under Review",
    topics: ["Explainability", "Mentored"],
    title: "Right for the Right Regions: Vision-Language Guided Evidence Alignment for Robust Classification",
    authors: "R. Yang, Dipkamal Bhusal, N. Rastogi",
    question: "Can vision-language supervision teach classifiers to ground predictions in the right visual evidence?",
    insight: "Aligns classifier attention with semantically grounded visual regions for stronger out-of-distribution robustness.",
    role: "Mentorship & Co-author",
    paper: null,
    code: null,
    bibtex: null
  },
  {
    selected: false,
    year: "2026",
    venue: "arXiv 2026",
    topics: ["Explainability", "Robustness"],
    title: "Training for Trustworthy Saliency Maps: Adversarial Training Meets Feature-Map Smoothing",
    authors: "Dipkamal Bhusal, M. Clifford, S. Rampazzi, N. Rastogi",
    question: "Can training objectives make post-hoc saliency maps inherently stable and faithful?",
    insight: "Pairs adversarial training with feature-map smoothing so attribution maps resist noise while staying faithful to model predictions.",
    role: "First Author",
    paper: null,
    code: null,
    bibtex: null
  },
  {
    selected: false,
    year: "2025",
    venue: "ACSAC WS 2025",
    topics: ["LLM Security"],
    title: "AthenaBench: A Dynamic Benchmark for Evaluating LLMs in Cyber Threat Intelligence",
    authors: "MT. Alam, Dipkamal Bhusal, S. Ahmad, N. Rastogi, P. Worth",
    question: "How do we evaluate LLM security reliability without benchmark contamination?",
    insight: "Extends SECURE and CTIBench into a dynamic, continually updated evaluation benchmark developed with Athena Software Group.",
    role: "Co-author (Research Scientist Intern)",
    paper: "https://arxiv.org/pdf/2511.01144",
    code: "https://github.com/Athena-Software-Group/athenabench",
    bibtex: `@inproceedings{alam2025athenabench,
  title={AthenaBench: A Dynamic Benchmark for Evaluating LLMs in Cyber Threat Intelligence},
  author={Alam, Md Tanvirul and Bhusal, Dipkamal and Ahmad, S. and Rastogi, Nidhi and Worth, P.},
  booktitle={ACSAC Cyber Threat Intelligence Workshop},
  year={2025}
}`
  },
  {
    selected: false,
    year: "2025",
    venue: "NeurIPS WS 2025",
    topics: ["Explainability", "Mentored"],
    title: "Learning to Look: Cognitive Attention Alignment with Vision-Language Models",
    authors: "R. Yang, Dipkamal Bhusal*, N. Rastogi",
    question: "Can VLMs guide CNNs toward human-aligned visual attention?",
    insight: "Extracts semantic attention priors from VLMs to train models that are right for the right reasons.",
    role: "Mentorship & Equal Contribution",
    paper: "https://arxiv.org/pdf/2509.21247",
    code: "https://github.com/ryanlyang/LearningToLook/",
    bibtex: `@inproceedings{yang2025learning,
  title={Learning to Look: Cognitive Attention Alignment with Vision-Language Models},
  author={Yang, Ryan L. and Bhusal, Dipkamal and Rastogi, Nidhi},
  booktitle={NeurIPS Workshop on CogInterp: Interpreting Cognition in Deep Learning Models},
  year={2025}
}`
  },
  {
    selected: false,
    year: "2025",
    venue: "NeurIPS WS 2025",
    topics: ["Explainability", "Mentored"],
    title: "Do Sparse Subnetworks Exhibit Cognitively Aligned Attention? Effects of Pruning on Saliency Map Fidelity, Sparsity, and Concept Coherence",
    authors: "S. Suwal, Dipkamal Bhusal*, M. Clifford, N. Rastogi",
    question: "What happens to a network's explanations when we prune away most of its weights?",
    insight: "Investigates how magnitude pruning and fine-tuning affect both low-level saliency map fidelity and high-level concept coherence.",
    role: "Mentorship & Equal Contribution",
    paper: "https://arxiv.org/pdf/2509.21387",
    code: "https://github.com/sanishsuwal7/Neurips-CogInterp/",
    bibtex: `@inproceedings{suwal2025sparse,
  title={Do Sparse Subnetworks Exhibit Cognitively Aligned Attention? Effects of Pruning on Saliency Map Fidelity, Sparsity, and Concept Coherence},
  author={Suwal, Sanish and Bhusal, Dipkamal and Clifford, Michael and Rastogi, Nidhi},
  booktitle={NeurIPS Workshop on CogInterp: Interpreting Cognition in Deep Learning Models},
  year={2025}
}`
  },
  {
    selected: false,
    year: "2025",
    venue: "NeurIPS WS 2025",
    topics: ["Robustness", "Explainability", "Mentored"],
    title: "Concept-Based Masking: A Patch-Agnostic Defense Against Adversarial Patch Attacks",
    authors: "A. Mehrotra, D. Peng, Dipkamal Bhusal*, N. Rastogi",
    question: "Can concept explanations neutralize adversarial patches without explicitly detecting them?",
    insight: "Identifies and suppresses the most influential adversarial concept activation vectors, outperforming PatchCleanser in clean and robust accuracy.",
    role: "Mentorship",
    paper: "https://arxiv.org/pdf/2510.04245",
    code: "https://github.com/ayushimehrotra/concept-masked-defense",
    bibtex: `@inproceedings{mehrotra2025concept,
  title={Concept-Based Masking: A Patch-Agnostic Defense Against Adversarial Patch Attacks},
  author={Mehrotra, Ayushi and Peng, Derek and Bhusal, Dipkamal and Rastogi, Nidhi},
  booktitle={NeurIPS Workshop on Reliable ML from Unreliable Data},
  year={2025}
}`
  },
  {
    selected: false,
    year: "2025",
    venue: "ACSAC 2025",
    topics: ["Robustness"],
    title: "R+R: Revisiting Static Feature-Based Android Malware Detection using Machine Learning",
    authors: "MT. Alam, Dipkamal Bhusal, N. Rastogi",
    question: "How well do classic static Android malware detectors hold up under realistic temporal drift?",
    insight: "Re-examines static ML malware pipelines across deduplication, temporal splits, and real-world distribution shifts.",
    role: "Co-author",
    paper: "https://arxiv.org/pdf/2409.07397",
    code: null,
    bibtex: `@inproceedings{alam2025rr,
  title={R+R: Revisiting Static Feature-Based Android Malware Detection using Machine Learning},
  author={Alam, Md Tanvirul and Bhusal, Dipkamal and Rastogi, Nidhi},
  booktitle={Annual Computer Security Applications Conference (ACSAC)},
  year={2025}
}`
  },
  {
    selected: false,
    year: "2024",
    venue: "NeurIPS WS 2024",
    topics: ["Explainability", "Mentored"],
    title: "Hessian Sets: Uncovering Feature Interactions in Image Classification",
    authors: "A. Mehrotra, Dipkamal Bhusal, N. Rastogi",
    question: "How can second-order curvature uncover interactive visual features?",
    insight: "Foundational study on Hessian-guided feature interaction discovery in image classifiers (ATTRIB Workshop).",
    role: "Mentorship & Co-author",
    paper: "https://openreview.net/pdf?id=qcDCKlP7Tk",
    code: null,
    bibtex: null
  },
  {
    selected: false,
    year: "2024",
    venue: "GLSVLSI 2024",
    topics: ["Robustness"],
    title: "Comprehensive Analysis of Consistency and Robustness of Machine Learning Models in Malware Detection",
    authors: "S. Kasarapu, Dipkamal Bhusal, N. Rastogi, SMP. Dinakarrao",
    question: "How consistent are ML malware classifiers under distribution and architectural stress?",
    insight: "Evaluates consistency and adversarial robustness across machine-learning malware detection models.",
    role: "Co-author",
    paper: "https://dl.acm.org/doi/pdf/10.1145/3649476.3658725",
    code: null,
    bibtex: null
  },
  {
    selected: false,
    year: "2023",
    venue: "RAID 2023",
    topics: ["LLM Security"],
    title: "Looking Beyond IoCs: Automatically Extracting Attack Patterns from CTI",
    authors: "MT. Alam, Dipkamal Bhusal, Y. Park, N. Rastogi",
    question: "How can we extract structured adversary behaviors—not just brittle indicators—from threat reports?",
    insight: "Automates extraction of higher-level attack patterns directly from unstructured Cyber Threat Intelligence text.",
    role: "Co-author",
    paper: "https://dl.acm.org/doi/pdf/10.1145/3600160.3600193",
    code: null,
    bibtex: null
  },
  {
    selected: false,
    year: "2022",
    venue: "arXiv 2022",
    topics: ["LLM Security"],
    title: "CyNER: A Python Library for Cybersecurity Named Entity Recognition",
    authors: "MT. Alam, Dipkamal Bhusal, Y. Park, N. Rastogi",
    question: "How can security teams reliably parse cybersecurity entities out of noisy threat text?",
    insight: "Open-source Python NER library uniting transformers, heuristics, and domain models for cybersecurity text.",
    role: "Co-author",
    paper: "https://arxiv.org/pdf/2204.05754",
    code: null,
    bibtex: null
  },
  {
    selected: false,
    year: "2021",
    venue: "arXiv 2021",
    topics: ["Explainability"],
    title: "Multi-Label Classification of Thoracic Diseases using Dense Convolutional Network on Chest Radiographs",
    authors: "Dipkamal Bhusal, S. Panday",
    question: "Can deep vision models assist clinicians in detecting multiple thoracic conditions simultaneously?",
    insight: "M.Sc. thesis research at Pulchowk Campus applying DenseNet architectures to multi-label chest X-ray diagnosis.",
    role: "First Author (M.Sc. Thesis, Tribhuvan University)",
    paper: "https://arxiv.org/pdf/2202.03583",
    code: null,
    bibtex: null
  }
];

/* Shared renderer for both index.html (selected) and publications.html (all) */
window.renderPublicationList = function renderPublicationList(container, items, state, onChange) {
  function escapeHtml(text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatAuthors(str) {
    const clean = state && state.stripAsterisk ? String(str).replace(/\*/g, "") : String(str);
    return escapeHtml(clean).replace(/(Dipkamal Bhusal\*?)/g, "<strong>$1</strong>");
  }

  function copyText(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      return navigator.clipboard.writeText(text);
    }
    return new Promise((resolve) => {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      try {
        document.execCommand("copy");
      } catch (err) {}
      document.body.removeChild(ta);
      resolve();
    });
  }

  if (!items.length) {
    container.innerHTML = `<div style="padding: 36px 0; font-size: 13.5px; color: var(--ink-muted);">No publications match this focus area yet.</div>`;
    return;
  }

  container.innerHTML = items
    .map((p, idx) => {
      const showExplain = state.expanded.has(p.title);
      const showBib = state.openBib === idx && Boolean(p.bibtex);
      return `
        <article class="pub-item quiet-row">
          <div class="pub-row-grid">
            <div class="pub-meta">
              <span class="pub-venue">${escapeHtml(p.venue)}</span>
              <span class="pub-year">${escapeHtml(p.year)}</span>
            </div>

            <div class="pub-body">
              <h3 class="pub-title">${escapeHtml(p.title)}</h3>
              <p class="pub-authors">${formatAuthors(p.authors)}</p>

              <div class="pub-actions">
                ${p.paper
                  ? `<a href="${p.paper}" target="_blank" rel="noopener" class="editorial-link editorial-link--accent">Paper PDF</a>`
                  : `<span class="pub-forthcoming">Preprint / Forthcoming</span>`}
                ${p.bibtex
                  ? `<button data-bib="${idx}" type="button" class="inline-btn">${showBib ? "Hide BibTeX" : "BibTeX"}</button>`
                  : ""}
                <button data-explain="${encodeURIComponent(p.title)}" type="button" class="inline-btn inline-btn--explain">
                  ${showExplain ? "Close explanation ×" : "Explain this paper →"}
                </button>
              </div>

              ${showExplain
                ? `<div class="lens-panel">
                    <div class="lens-question">“${escapeHtml(p.question)}”</div>
                    <p class="lens-insight">${escapeHtml(p.insight)}</p>
                  </div>`
                : ""}

              ${showBib
                ? `<div class="bibtex-panel">
                    <button data-copy-bib="${idx}" type="button" class="copy-pill bibtex-copy ${state.copiedBibIdx === idx ? "is-copied" : ""}">
                      ${state.copiedBibIdx === idx ? "Copied ✓" : "Copy"}
                    </button>
                    <pre>${escapeHtml(p.bibtex)}</pre>
                  </div>`
                : ""}
            </div>
          </div>
        </article>
      `;
    })
    .join("");

  container.querySelectorAll("[data-explain]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const title = decodeURIComponent(btn.dataset.explain);
      if (state.expanded.has(title)) state.expanded.delete(title);
      else state.expanded.add(title);
      onChange();
    });
  });

  container.querySelectorAll("[data-bib]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.bib);
      state.openBib = state.openBib === idx ? null : idx;
      state.copiedBibIdx = null;
      onChange();
    });
  });

  container.querySelectorAll("[data-copy-bib]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.copyBib);
      const item = items[idx];
      if (!item || !item.bibtex) return;
      copyText(item.bibtex).then(() => {
        state.copiedBibIdx = idx;
        onChange();
      });
    });
  });
};
