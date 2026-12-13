// src/content/profile.ts — SINGLE SOURCE OF TRUTH. Do not add facts not present here.
export type { Status } from '../lib/status';
import type { Status } from '../lib/status';

export const person = {
  name: "Suryodaya Bikram Shahi",
  nameDevanagari: null as string | null, // DEVANAGARI_NAME_TBD — supplied by Suryodaya only
  location: "Kathmandu, Nepal",
  oneLiner: "AI researcher and founder from Kathmandu, building AI that is accessible, adaptable and affordable — for Nepal and other low-resource places.",
  throughline: "Making AI accessible, adaptable and affordable.",
  interests: ["Multisensory / egocentric AI", "World models", "Wearables & assistive tech", "Edge AI", "Low-resource language AI", "AI policy for low-resource countries"],
  links: {
    linkedin: "https://www.linkedin.com/in/suryodaya-b-shahi/",
    github: "https://github.com/SirAlchemist1",
    orcid: "https://orcid.org/0009-0000-2961-440X",
    ancodaGithub: "https://github.com/ancoda-labs",
    email: "shahisuryodaya@gmail.com",
    phone: "(+977) 9808109687",
    ancoda: "https://ancodalabs.com",
  },
  roles: [
    {
      title: "Founder & Research Lead",
      org: "Ancoda Labs",
      place: "Kathmandu, Nepal",
      start: "2026-02",
      bullets: [
        "Designed and built, from scratch, a Nepali-first byte-level BPE tokenizer for Devanagari languages, English, Romanized Nepali and math, with Unicode-aware akshara segmentation so token boundaries never split grapheme clusters.",
        "Built the full pipeline: segmentation algorithms, training infrastructure, data processing, evaluation and cross-engine equivalence testing.",
        "Lowest mean tokens per word across 7 Devanagari languages against 20 tokenizers at every vocabulary size, on FLORES+ and a sealed test set (paired bootstrap 95% CIs).",
        "Released the code and tokenizers publicly on GitHub and Hugging Face.",
        "Nepal's first multilingual clinical scribe, turning spoken consultations into structured medical notes; built in Mar 2026, now used by 20 doctors across two hospitals.",
        "Parichaya AI: Identity verification with in-house liveness detection and Devanagari OCR; deployed with two payment service providers since Sep 2026.",
        "Ancoda Atlas: Open-source disaster intelligence platform providing multilingual alerts and situational awareness; used by 17,000+ people during the Bhotekoshi flood response.",
      ],
    },
    { title: "Visiting AI Policy Research Fellow", org: "Policy Research Institute (PRI), Government of Nepal", start: "2026-06", end: "present" },
  ],
};

export const education = [
  { degree: "MS, Data Science", school: "University of Maryland, College Park", end: "Dec 2025", gpa: "3.888/4.0" },
  { degree: "B.Tech, Software Engineering", school: "Delhi Technological University", start: "2019", end: "2023", gpa: "CGPA 8.22/10", note: "ICCR fully funded Government of India scholarship (General Scholarship Scheme)" },
  { degree: "Summer course: DGMD S-14 — Wearable Devices and Computer Vision", school: "Harvard Division of Continuing Education" },
  { degree: "School", school: "Kendriya Vidyalaya, Embassy of India, Kathmandu" },
];

export const experience = [
  { role: "AI researcher", org: "Harvard Ophthalmology AI & Robotics Lab (Mass Eye and Ear / Harvard Medical School)", pi: "Dr. Mengyu Wang", start: "May 2025", end: "May 2026",
    bullets: [
      "VISTA: egocentric dataset recorded with Meta Project Aria glasses for blind and low-vision users.",
      "Recorded 1,000+ sessions (997 in the final benchmark); handled consent and face blurring; co-led the dataset team.",
      "Built annotation automation with the Google Drive API, OpenCV and the Anthropic API.",
    ] },
  { role: "AI Researcher", org: "UMD Perception and Robotics Group",
    summary: "Tools that align camera, audio and motion recordings of violinists in time and space, so the data can be used for learning.",
    bullets: [
      "VioPose work: camera/audio/motion synchronization and calibration tools.",
      "Vector-correction module that reduced finger-joint drift by ~30%.",
    ] }, // NO VioPose / Vio-DDSP paper claims
  { role: "Research Intern", org: "Delhi Technological University", pi: "Priya Singh", start: "Jan 2022", end: "Jun 2023", bullets: ["Vehicle trajectory prediction."] },
  {
    role: "Research Intern",
    org: "Macquarie University (Remote)",
    pi: "Dr. Usman Naseem",
    start: "Jul 2023",
    end: "Oct 2023",
    bullets: [
      "Contributed to data collection, annotation and text normalization for ENeMeme, a dataset of 4,211 code-switched Nepali–English memes for sentiment and hate-speech detection, published in WWW Companion 2025 (Thapa et al.).",
    ],
  },
  { role: "Summer Intern, IT Department", org: "Nepal Electricity Authority", start: "May 2022", end: "Jul 2022", bullets: ["ML inventory model."] },
  { role: "Visiting AI Policy Research Fellow", org: "Policy Research Institute (PRI), Government of Nepal", start: "Jun 2026", end: "present",
    bullets: [
      "Contributed inputs to Nepal's AI/digital policy work via PRI, which were forwarded to the Prime Minister's Office.",
      "Organized a meetup of AI practitioners from across Nepal to gather public feedback for AI policy.",
    ] },
  {
    role: "Research Collaborator, Remote",
    org: "Research Collaboration with Dr. Bipendra Basnyat (AI SENSE / UMBC)",
    start: "Sep 2026",
    end: "present",
    bullets: [
      "Co-developing low-power field devices for Nepal that detect wildlife from video and audio and respond with directed sound, designed around tight power, latency and connectivity limits.",
    ],
  },
  { role: "Co-founder & CTO", org: "Kaushala", start: "2022", end: "2024",
    bullets: ["Edtech teaching financial literacy to students in classes 6–9.", "Bootstrapped to 6 schools and 1,000+ students."] },
  { role: "Business Development", org: "Damaru Gaming", start: "2021", end: "2022",
    bullets: ["Team won the VCC Nepal/Bhutan qualifiers and played the South Asia regionals.", "Business development for the team, not a player."] },
  { role: "Campus Partner (volunteer)", org: "Perplexity", bullets: ["Volunteer campus partner, science and technology."] },
];

export const publications = [
  { id: "vista", title: "VISTA: A Multimodal Egocentric Benchmark for Goal-Oriented Perception and Assistance to Blind and Low-Vision Users",
    venue: "CVPR 2027", status: "under-review" as Status, statusLabel: "Under review, CVPR 2027", contribution: "Co-first author (equal contribution)",
    summary: "A benchmark that tests whether AI can answer the practical questions blind and low-vision people ask, using what smart glasses see, hear and sense.",
    authors: ["Noé Mosca","Mohamed Rayan Barhdadi","Muhammad Hamza","Joshua Yeh","Suryodaya Bikram Shahi","Zhiyan Li","Selim-Antoine Lali","Weiyue Li","Hasan Kurban","Erchin Serpedin","Gang Luo","Yue Zhang","Minghan Li","Mengyu Wang"], // order as on arXiv v1; equal-contribution marks must match the paper PDF
    arxiv: "2610.22822", arxivUrl: "https://arxiv.org/abs/2610.22822", projectPage: "https://harvard-ai-and-robotics-lab.github.io/VISTA/",
    facts: ["~1,000 egocentric recordings captured with Project Aria glasses", "six sensor streams used as model inputs", "three annotation types across ten task categories", "14 vision-language models evaluated zero-shot plus a lightweight multimodal baseline"] },
  { id: "devanagari-tokenizer", title: "Fewer Tokens Are Not Enough: A Devanagari Tokenizer with Protected Letter Units, Tested at the Model Level",
    venue: null, status: "preprint" as Status, statusLabel: "Preprint (arXiv) — venue TBD", contribution: "Sole author",
    summary: "A tokenizer that never splits a Devanagari letter unit (akshara), tested for its effect on how models perform, not only on token counts.", authors: ["Suryodaya Bikram Shahi"],
    arxiv: "2612.03368", arxivUrl: "https://arxiv.org/abs/2612.03368",
    page: "https://www.ancodalabs.com/research/ancoda-tokenizer",
    code: "https://github.com/SirAlchemist1/ancoda-tokenizer",
    huggingface: "https://huggingface.co/SirAlchemist1/ancoda-tokenizer", license: "CC BY-NC 4.0" },
  { id: "trajectory-survey", title: "Deep Learning Methods for Vehicle Trajectory Prediction: A Survey",
    venue: "International Conference on IoT Based Control Networks and Intelligent Systems (ICICNIS 2023), Springer LNNS vol. 789, pp. 539–554",
    status: "published" as Status, statusLabel: "Published", date: "First online 28 November 2023",
    summary: "Systematic review of deep learning methods for vehicle trajectory prediction: problem formulation, a taxonomy by output type, social context, and technique, comparisons on shared datasets, and open research gaps.",
    authors: ["Shuvam Shiwakoti", "Suryodaya Bikram Shahi", "Priya Singh"],
    doi: "10.1007/978-981-99-6586-1_37",
    page: "https://link.springer.com/chapter/10.1007/978-981-99-6586-1_37" },
  { id: "ai-public-service-nepal", title: "Application of AI in Public Service Delivery in Nepal: Inception Report",
    venue: "Policy Research Institute, Government of Nepal", date: "Oct 2026", status: "policy-report" as Status, statusLabel: "Policy paper",
    summary: "Inception report on applying AI in public service delivery in Nepal, for the Policy Research Institute.",
    authors: ["Mukti Ram Rijal","Ashok Pandey","Parbat Bhattarai","Suryodaya B. Shahi","Sushan Tamang"] },
  { id: "edge-tail-latency", title: "Why Mean FPS Hides Deployment Bottlenecks: Latency, Clocks, and Post-Processing in Edge Vision",
    venue: null, status: "coming-soon" as Status, statusLabel: "Preprint coming to arXiv; to be submitted to the Journal of Systems Architecture",
    contribution: "Second author",
    summary: "Edge detectors are compared by one mean-FPS number. A five-part reporting protocol that judges them by tail latency, tested on YOLOv8n across a virtual machine, a Windows desktop and a Jetson Thor.",
    authors: ["Arpan Bom", "Suryodaya Bikram Shahi"],
    preprintUrl: null as string | null, // fill in the arXiv link once it is live
    facts: ["30 edge detector papers audited: none swept CPU thread count, 4 reported a tail percentile", "60 ms p99 budget: met in 57 of 58 sweeps", "TensorRT throughput up 1.4–2.4× with locked Jetson Thor clocks", "CPU path used 7–12× the energy per frame of TensorRT"] },
]; // NO OTHER PUBLICATIONS EXIST.

export const ancoda = {
  legalName: "Ancoda Labs Pvt. Ltd.", url: "https://ancodalabs.com", started: "Feb 2026", incorporated: "27 April 2026",
  descriptor: "Nepal's AI research and deployment company",
  tagline: "The future, encoded.",
  nameOrigin: "From Nepali आँकडा (data) + encoder.",
  mission: "We develop safe models and tools for the frontier — built on what the current frontier has never seen. We believe AI will transform how nations work, and a nation that builds, holds, and governs its own AI will have its future in its hands. We exist so Nepal is in that position.",
  founderLine: "Built in Nepal. Built for the world.",
  researchArm: "A4 Research Lab",
  programs: ["Member of the NVIDIA Inception program"],
  coverage: [
    { outlet: "TechPana", date: "4 December 2026", lang: "ne",
      title: "नेपाली स्टार्टअपले बनायो एआईमा देवनागरी लिपिको प्रयोग सस्तो र प्रभावकारी बनाउने टोकनाइजर सिस्टम",
      url: "https://techpana.com/nepali-startup-ai-devanagari-tokenizer/" },
    { outlet: "TechPana", date: "25 July 2026",
      title: "Building Nepal's AI Future: The Vision Behind Ancoda Labs and Its Mission to Put Nepali Innovation on the Global Map",
      url: "https://techpana.com/2026/158062/building-nepals-ai-future-the-vision-behind-ancoda-labs-and-its-mission-to-put-nepali-innovation-on-the-global-map" },
    { outlet: "Fortune Nepal", date: null,
      title: "Returned to Kathmandu to establish Ancoda Labs",
      url: "https://www.instagram.com/p/DbWCvK9Ml3S/" },
    { outlet: "Digital Nepal Conclave", date: "20 September 2026", place: "The Plaza, Pulchowk",
      title: "Ancoda Labs as a Digital Spark",
      url: "https://www.instagram.com/p/DddBXfejFQ7/" },
  ],
  partners: ["Strategic compute partner to Tarka (an AI inference platform for Nepal)"],
  palette: ["emerald", "obsidian", "white"], motif: "hexagonal prism",
};

/** Press and stats pages on Damaru Gaming at VALORANT Conquerors Championship 2021 (Nepal & Bhutan). URLs only; no invented match stats. */
export const damaru = {
  team: "Damaru Gaming",
  year: "2021",
  coverage: [
    { outlet: "Sportskeeda", year: "2021",
      title: "Damaru Gaming qualified for Valorant Conquerors Championship after beating Team Legion in the Nepal & Bhutan qualifier",
      url: "https://www.sportskeeda.com/valorant/news-damaru-gaming-qualified-valorant-conquerors-championship-beating-team-legion-nepal-bhutan-qualifier" },
    { outlet: "VALO2ASIA", year: "2021",
      title: "VALORANT Conquerors Championship — overview, dates, qualifiers, broadcast, and more",
      url: "https://valo2asia.com/news/valorant-conquerors-championship" },
    { outlet: "NODWIN Gaming", year: "2021",
      title: "Facebook post on Damaru Gaming preparing for the VCC grand final playoffs",
      url: "https://www.facebook.com/NODWINGaming/posts/damarugaming-are-now-preparing-for-the-vcc-grand-final-playoffs-heres-what-gadaf/4343546322372630/" },
    { outlet: "Routine of Nepal Banda", year: "2021",
      title: "Facebook post on Damaru Gaming and the Nepali Valorant community at the VCC",
      url: "https://www.facebook.com/officialroutineofnepalbanda/posts/back-to-back-achievement-for-nepali-esports-community-nepali-valorant-team-damar/5159491357416949/" },
    { outlet: "Khumbu Esports",
      title: "Facebook page",
      url: "https://www.facebook.com/khumbuesports/" },
    { outlet: "Liquipedia", year: "2021",
      title: "VALORANT Conquerors Championship — Nepal and Bhutan",
      url: "https://liquipedia.net/valorant/VALORANT_Conquerors_Championship/Nepal_and_Bhutan" },
    { outlet: "Liquipedia", year: "2021",
      title: "VALORANT Conquerors Championship",
      url: "https://liquipedia.net/valorant/VALORANT_Conquerors_Championship" },
    { outlet: "VLR.gg", year: "2021",
      title: "Damaru Gaming",
      url: "https://www.vlr.gg/team/5900/damaru-gaming" },
    { outlet: "VLR.gg", year: "2021",
      title: "Damaru Gaming vs Global Esports — Valorant Conquerors Championship group stage",
      url: "https://www.vlr.gg/33039/damaru-gaming-vs-global-esports-valorant-conquerors-championship-group-stage-opening-b" },
    { outlet: "THESPIKE.GG", year: "2021",
      title: "PN Crew vs Damaru Gaming",
      url: "https://www.thespike.gg/match/pn-crew-damaru-gaming/40788" },
    { outlet: "Esports Charts",
      title: "Damaru (Valorant)",
      url: "https://escharts.com/teams/valorant/damaru" },
  ],
};

export const products = [
  { id: "danta-med", name: "Danta Med", nameDevanagari: "दन्त-मेड", parent: "Danta — multilingual ambient AI platform", status: "in-use" as Status,
    url: "https://danta-med.ancodalabs.com",
    summary: "Nepal's first multilingual clinical AI scribe (first vertical of Danta).",
    facts: ["Built March 2026", "Used by 20 doctors across 2 hospitals", "On-device, offline speech transcription with speaker diarization",
      "Notes generated by an open-weight medical model fine-tuned for Nepali and regional languages, running on a hospital server hosted by Ancoda",
      "Helps hospitals keep digital OPD records and prescriptions"],
    recognition: ["Nepal's national nominee — World Summit Awards (WSA) 2026, Health & Well-Being"],
    deckUrl: "https://siralchemist1.github.io/DantaPPT/?v=3",
    deckRepo: "https://github.com/SirAlchemist1/DantaPPT",
    /** DantaPPT hash / slide index for LIVE DEMO (on-deck label 08, id s8). */
    deckSlide: 8 },
  { id: "parichaya-ai", name: "Parichaya AI", status: "in-use" as Status, url: "https://parichaya-ai.ancodalabs.com",
    summary: "Identity verification with in-house liveness detection and Devanagari OCR.",
    facts: ["In use since Sep 2026 by 2 payment service providers", "Identity verification with in-house liveness detection and Devanagari OCR"] },
  { id: "ancoda-atlas", name: "Ancoda Atlas", status: "deployed" as Status, url: "https://atlas.ancodalabs.com",
    floodUrl: "https://atlas.ancodalabs.com/bhotekoshi-flood", repo: "https://github.com/ancoda-labs/Ancoda-Atlas", license: "AGPL-3.0",
    summary: "Open-source natural-hazard and disaster intelligence platform for Nepal.",
    facts: ["Deployed Aug 2026", "Used by 17k+ people during the Bhotekoshi flood"],
    features: ["Alerts", "Crowdsourced photo upload", "Structured news", "Searchable name list", "AI news summaries in 100+ languages", "Helpline info"] },
  { id: "devanagari-tokenizer", name: "Ancoda Devanagari Tokenizer", status: "deployed" as Status, kind: "research asset", see: "publications.devanagari-tokenizer" },
  { id: "nepali-ocr", name: "Nepali / Devanagari OCR", status: "coming-soon" as Status, summary: "Coming soon." },
  { id: "drones", name: "FPV and medicine/relief delivery drones", status: "exploration" as Status, summary: "Exploration in progress with Tri Vision (part of the Vision One team)." },
];

export const ventures = [
  { name: "Kaushala", year: "2022", role: "Co-founder & CTO", summary: "Edtech for financial literacy, classes 6–9; bootstrapped to 6 schools and 1,000+ students." },
];

export const talks = [
  { title: "AI Workshop for central bank staff", host: "Nepal Rastra Bank", date: "1 Oct 2026",
    url: "https://www.linkedin.com/posts/suryodaya-b-shahi_artificialintelligence-centralbanking-nepal-ugcPost-7520790817154719744-gY0F" },
  { title: "AI in Surgery (keynote)", host: "Global Surgical Simulation Network", date: null },
  { title: "AI for banking — executive masterclass", host: null, date: "May 2026" },
  { title: "Sovereign AI panel", host: null, date: null },
];

/** LinkedIn posts sent with the talks. The Nepal Rastra Bank post is on that talk above. */
export const talkPosts = [
  { title: "Three rooms. One realization.",
    url: "https://www.linkedin.com/posts/suryodaya-b-shahi_three-rooms-one-realization-in-the-past-ugcPost-7463466648063242241-WelR" },
  { title: "LinkedIn", url: "https://www.linkedin.com/feed/update/urn:li:activity:7508041204174090240/" },
  { title: "LinkedIn", url: "https://www.linkedin.com/feed/update/urn:li:activity:7475248476659011584/" },
];

export const awards = [
  { title: "National nominee (Nepal), World Summit Awards 2026, Health & Well-Being", org: "Danta Med", year: "2026" },
  { title: "Perplexity AI Campus Partner", org: "University of Maryland", year: "2025" },
  { title: "ICCR Scholar", org: "Government of India", year: "2019",
    note: "One of about 600 ICCR scholarships awarded worldwide each year, all disciplines and degree levels combined." },
  { title: "Rank 1, Science Olympiad (Gold Medalist)", org: "TechFest, IIT Bombay", year: "2018" },
  { title: "Karate silver medal for Nepal", org: "SKIF India–Nepal", year: "2015" },
  { title: "Shotokan Karate Sho-Dan (black belt)", org: null, year: null },
];

export const service = [
  { title: "Reviewer", venue: "CVPR 2027" },
  { title: "Reviewer", venue: "MM4SG Workshop, ACM TheWebConf 2026 (OpenReview)" },
];

/** From the CV; kept in profile.ts as the only source of facts. */
export const skills = [
  { label: "Programming", items: ["Python", "SQL", "Rust"] },
  { label: "Machine learning", items: ["PyTorch", "Hugging Face Transformers", "Vision-language models", "LoRA", "Efficient language models"] },
  { label: "Research", items: ["Multimodal learning", "Computer vision", "Egocentric vision", "3D pose estimation", "Tokenization", "NLP evaluation", "Spatiotemporal modeling"] },
  { label: "Tools and infrastructure", items: ["Git", "Docker", "AWS", "OpenCV", "Meta Project Aria", "Label Studio", "lm-evaluation-harness"] },
];

export type JourneyImpact = {
  id: string;
  label: string;
  reach: string;
  detail: string;
  lon: number;
  lat: number;
  /** Primary count for reach viz (speakers, doctors, people, sessions, etc.). */
  impactScale: number;
  /** Secondary count when the map draws sites (hospitals, providers). */
  impactSites?: number;
  /** @deprecated Preview thumbnails; full map derives ring size from impactScale. */
  ring?: number;
  href?: string;
};

/** Reach of current work on the journey map. Coordinates are approximate map anchors, not office addresses. */
export const journeyImpacts: JourneyImpact[] = [
  {
    id: 'devanagari',
    label: 'Devanagari-speaking South Asia',
    reach: '600+ million speakers',
    detail: 'Ancoda Devanagari tokenizer — public on GitHub and Hugging Face.',
    lon: 79,
    lat: 26,
    impactScale: 600_000_000,
    ring: 9,
    href: '/research/devanagari-tokenizer',
  },
  {
    id: 'nepal-hospitals',
    label: 'Nepal — clinical scribe',
    reach: '20 doctors across 2 hospitals',
    detail: 'Danta Med turns spoken consultations into structured notes on hospital servers.',
    lon: 85.45,
    lat: 27.85,
    impactScale: 20,
    impactSites: 2,
    href: '/ancoda/danta-med',
  },
  {
    id: 'nepal-fintech',
    label: 'Nepal — identity verification',
    reach: '2 payment service providers since Sep 2026',
    detail: 'Parichaya AI with in-house liveness detection and Devanagari OCR.',
    lon: 85.05,
    lat: 27.55,
    impactScale: 2,
    impactSites: 2,
    href: '/ancoda/parichaya-ai',
  },
  {
    id: 'nepal-disaster',
    label: 'Nepal — disaster intelligence',
    reach: '17,000+ people during the Bhotekoshi flood',
    detail: 'Ancoda Atlas multilingual alerts and situational awareness.',
    lon: 85.75,
    lat: 27.95,
    impactScale: 17_000,
    href: '/ancoda/ancoda-atlas',
  },
  {
    id: 'vista',
    label: 'Assistive egocentric AI',
    reach: '997-session VISTA benchmark',
    detail: 'Goal-oriented perception for blind and low-vision users on Project Aria glasses.',
    lon: -71.06,
    lat: 42.36,
    impactScale: 997,
    ring: 3.5,
    href: '/research/vista',
  },
];

export const personal = {
  school: "Head boy, Kendriya Vidyalaya (Embassy of India school), Kathmandu",
  childhood: "Lived in Canada as a child (2008–2010)",
  music:
    "Self-taught guitar, keyboard and drums; sings and DJs; won a French singing competition at Alliance Française Nepal with Stromae's Papaoutai",
  running: "Finished a 20 km Kathmandu hill run with Mira Rai with no training",
  esports:
    "Played competitively, then business development for the team that won the VCC Nepal/Bhutan qualifiers and reached the South Asia regionals",
  interests: ["Edge devices", "VR/AR", "Geopolitics", "Philosophy of physics and consciousness"],
  ritual: "Every morning starts the same way: a new quote on the whiteboard",
};
