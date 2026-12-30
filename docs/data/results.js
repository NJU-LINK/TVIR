// Published scores are stored as reported, including rounded aggregates.
// Community entries use { system, source: "community", date: "YYYY-MM-DD",
// organization, links: { Paper, Code, Website }, scores: { Overall, TA, ... } }.
// The system name links to Website, then Code, then Paper, in that order.
// Omit unavailable links and use null for missing scores.
const tvirLinks = { Code: "https://github.com/NJU-LINK/TVIR" };
const paperResults = [
  {
    system: "TVIR-Agent (Claude-4.5-Sonnet)",
    links: tvirLinks,
    scores: {
      Overall: 74.44, TA: 70.12, VA: 78.76,
      CS: 51.20, IA: 81.09, WQ: 69.88, ADB: 72.22, FLC: 76.20,
      FQ: 87.17, MC: 77.80, FCQ: 74.49, FCI: 76.75, CSC: 77.58,
    },
  },
  {
    system: "TVIR-Agent (Qwen3-Max)",
    links: tvirLinks,
    scores: {
      Overall: 73.53, TA: 70.03, VA: 77.03,
      CS: 53.68, IA: 76.69, WQ: 69.30, ADB: 67.48, FLC: 83.00,
      FQ: 91.71, MC: 67.80, FCQ: 72.44, FCI: 74.56, CSC: 78.63,
    },
  },
  {
    system: "TVIR-Agent (GLM-4.7)",
    links: tvirLinks,
    scores: {
      Overall: 72.62, TA: 71.64, VA: 73.61,
      CS: 68.64, IA: 71.98, WQ: 69.20, ADB: 68.16, FLC: 80.20,
      FQ: 84.61, MC: 62.55, FCQ: 70.13, FCI: 73.39, CSC: 77.35,
    },
  },
  {
    system: "Manus-1.6",
    links: { Website: "https://manus.im/en/blog/manus-max-release" },
    scores: {
      Overall: 69.73, TA: 69.42, VA: 70.04,
      CS: 45.57, IA: 74.12, WQ: 72.15, ADB: 62.84, FLC: 92.40,
      FQ: 86.27, MC: 70.75, FCQ: 66.14, FCI: 71.03, CSC: 56.02,
    },
  },
  {
    system: "Claude-4.5-Sonnet w/Search",
    links: { Website: "https://www.anthropic.com/news/claude-sonnet-4-5" },
    scores: {
      Overall: 68.72, TA: 70.15, VA: 67.30,
      CS: 47.53, IA: 79.32, WQ: 69.37, ADB: 70.52, FLC: 84.00,
      FQ: 90.24, MC: 63.85, FCQ: 61.47, FCI: 53.43, CSC: 67.49,
    },
  },
  {
    system: "Genspark Deep Research",
    links: { Website: "https://www.genspark.ai/agents?type=agentic_deep_research" },
    scores: {
      Overall: 66.99, TA: 68.70, VA: 65.29,
      CS: 35.27, IA: 83.71, WQ: 69.28, ADB: 70.64, FLC: 84.60,
      FQ: 92.87, MC: 70.70, FCQ: 63.58, FCI: 59.00, CSC: 40.28,
    },
  },
  {
    system: "Perplexity Deep Research",
    links: { Website: "https://www.perplexity.ai/en-GB/hub/blog/introducing-perplexity-deep-research" },
    scores: {
      Overall: 61.20, TA: 68.95, VA: 53.46,
      CS: 44.60, IA: 81.03, WQ: 67.60, ADB: 70.64, FLC: 80.90,
      FQ: 73.62, MC: 62.90, FCQ: 59.02, FCI: 63.41, CSC: 8.35,
    },
  },
  {
    system: "Grok-4.1-Thinking DeepSearch",
    links: { Website: "https://x.ai/news/grok-4-1" },
    scores: {
      Overall: 52.49, TA: 58.56, VA: 46.43,
      CS: 17.72, IA: 60.65, WQ: 67.68, ADB: 57.58, FLC: 89.20,
      FQ: 80.43, MC: 52.15, FCQ: 47.04, FCI: 46.76, CSC: 5.75,
    },
  },
  {
    system: "Gemini-3-Pro Deep Research",
    links: { Website: "https://blog.google/innovation-and-ai/technology/developers-tools/deep-research-agent-gemini-api/" },
    scores: {
      Overall: null, TA: 58.52, VA: null,
      CS: 14.96, IA: 58.31, WQ: 66.88, ADB: 63.94, FLC: 88.50,
      FQ: null, MC: null, FCQ: null, FCI: null, CSC: null,
    },
  },
].map((entry) => ({
  ...entry,
  source: "paper",
  date: "2026-06",
}));

const communityResults = [];
