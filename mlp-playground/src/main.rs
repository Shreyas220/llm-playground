use std::collections::HashMap;
use std::f32::consts::PI;
use std::fs::File;
use std::io::{BufRead, BufReader};

// ============================================================================
// TYPE ALIASES (matching attention-playground style)
// ============================================================================

type Vector = Vec<f32>;
type Embeddings = HashMap<String, Vector>;

const EMBEDDING_DIM: usize = 50;
const GLOVE_PATH: &str = "data/glove.6B.50d.txt";

// ============================================================================
// SEMANTIC CATEGORIES - The "interpretable neurons"
// ============================================================================

/// Each category represents a "neuron" that detects a semantic concept.
/// The seed words define what that neuron responds to.
struct SemanticCategory {
    name: &'static str,
    seed_words: &'static [&'static str],
}

const CATEGORIES: &[SemanticCategory] = &[
    SemanticCategory {
        name: "Animal",
        seed_words: &[
            "cat", "dog", "bird", "fish", "lion", "tiger", "bear", "horse", "elephant", "mouse",
        ],
    },
    SemanticCategory {
        name: "Action",
        seed_words: &[
            "run", "jump", "walk", "eat", "sleep", "talk", "play", "read", "write", "work",
        ],
    },
    SemanticCategory {
        name: "Emotion",
        seed_words: &[
            "happy", "sad", "angry", "excited", "scared", "calm", "love", "hate", "joy", "fear",
        ],
    },
    SemanticCategory {
        name: "Place",
        seed_words: &[
            "city", "country", "house", "building", "school", "office", "park", "street", "home",
            "town",
        ],
    },
    SemanticCategory {
        name: "Object",
        seed_words: &[
            "book", "table", "chair", "car", "phone", "computer", "door", "window", "pen", "cup",
        ],
    },
    SemanticCategory {
        name: "Abstract",
        seed_words: &[
            "time", "truth", "idea", "thought", "freedom", "knowledge", "power", "hope", "dream",
            "peace",
        ],
    },
];

// ============================================================================
// MATH UTILITIES
// ============================================================================

fn dot_product(a: &Vector, b: &Vector) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn vector_add(a: &Vector, b: &Vector) -> Vector {
    a.iter().zip(b.iter()).map(|(x, y)| x + y).collect()
}

fn vector_scale(v: &Vector, s: f32) -> Vector {
    v.iter().map(|x| x * s).collect()
}

fn vector_norm(v: &Vector) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

fn normalize(v: &Vector) -> Vector {
    let norm = vector_norm(v);
    if norm > 0.0 {
        vector_scale(v, 1.0 / norm)
    } else {
        v.clone()
    }
}

// ============================================================================
// ACTIVATION FUNCTIONS
// ============================================================================

fn relu(x: f32) -> f32 {
    x.max(0.0)
}

fn relu_vec(v: &Vector) -> Vector {
    v.iter().map(|&x| relu(x)).collect()
}

fn gelu(x: f32) -> f32 {
    // GELU(x) = x * Φ(x) where Φ is CDF of standard normal
    // Approximation: 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x³)))
    let coef = (2.0 / PI).sqrt();
    0.5 * x * (1.0 + (coef * (x + 0.044715 * x.powi(3))).tanh())
}

fn gelu_vec(v: &Vector) -> Vector {
    v.iter().map(|&x| gelu(x)).collect()
}

// ============================================================================
// GLOVE LOADING
// ============================================================================

fn load_glove_embeddings(path: &str) -> Embeddings {
    println!("Loading GloVe embeddings from {}...", path);
    let file = File::open(path).expect("Could not open embeddings file");
    let reader = BufReader::new(file);

    let mut embeddings = HashMap::new();
    let mut count = 0;

    for line in reader.lines() {
        let line = line.expect("Could not read line");
        let parts: Vec<&str> = line.split_whitespace().collect();

        if parts.len() != EMBEDDING_DIM + 1 {
            continue;
        }

        let word = parts[0].to_lowercase();
        let vector: Vector = parts[1..]
            .iter()
            .map(|s| s.parse::<f32>().unwrap_or(0.0))
            .collect();

        embeddings.insert(word, vector);
        count += 1;

        if count % 100000 == 0 {
            println!("   Loaded {} words...", count);
        }
    }

    println!("Loaded {} word embeddings\n", count);
    embeddings
}

// ============================================================================
// CENTROID COMPUTATION - Building "interpretable neurons"
// ============================================================================

/// Computes the centroid (average embedding) for a semantic category.
/// This centroid becomes the weight vector for our "feature detector" neuron.
fn compute_centroid(category: &SemanticCategory, embeddings: &Embeddings) -> Option<Vector> {
    let mut sum = vec![0.0; EMBEDDING_DIM];
    let mut count = 0;

    for &word in category.seed_words {
        if let Some(emb) = embeddings.get(word) {
            sum = vector_add(&sum, emb);
            count += 1;
        }
    }

    if count > 0 {
        let centroid = vector_scale(&sum, 1.0 / count as f32);
        Some(normalize(&centroid)) // Normalize for consistent comparison
    } else {
        None
    }
}

/// Builds the interpretable MLP weights from semantic centroids.
/// Each row of W1 is a normalized centroid = one "feature detector".
fn build_interpretable_weights(embeddings: &Embeddings) -> (Vec<Vector>, Vec<String>) {
    let mut weights = Vec::new();
    let mut names = Vec::new();

    for category in CATEGORIES {
        if let Some(centroid) = compute_centroid(category, embeddings) {
            weights.push(centroid);
            names.push(category.name.to_string());
        }
    }

    (weights, names)
}

// ============================================================================
// VISUALIZATION
// ============================================================================

fn print_bar(value: f32, max_value: f32, max_width: usize, fires: bool) -> String {
    let normalized = if max_value > 0.0 {
        (value / max_value).max(0.0).min(1.0)
    } else {
        0.0
    };
    let bar_len = (normalized * max_width as f32) as usize;
    let bar: String = "█".repeat(bar_len);

    if fires {
        format!("{}  ← FIRES!", bar)
    } else {
        bar
    }
}

fn print_activation_table(activations: &[(String, f32)], threshold: f32) {
    let max_val = activations
        .iter()
        .map(|(_, v)| *v)
        .fold(f32::NEG_INFINITY, f32::max);

    println!("Feature Neuron Activations:");
    for (name, value) in activations {
        let fires = *value >= threshold;
        let bar = print_bar(*value, max_val, 20, fires);
        println!("  {:<10} {:>5.2}  {}", name, value, bar);
    }
}

// ============================================================================
// DEMO 1: FEATURE DETECTION
// ============================================================================

fn feature_demo(input: &str, embeddings: &Embeddings) {
    // Parse input - could be single word or phrase
    let words: Vec<&str> = input
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphabetic()))
        .filter(|w| !w.is_empty())
        .collect();

    if words.is_empty() {
        println!("No valid words found in input.");
        return;
    }

    // Build interpretable weights
    let (centroids, names) = build_interpretable_weights(embeddings);

    if words.len() == 1 {
        // Single word analysis
        let word = words[0].to_lowercase();
        match embeddings.get(&word) {
            Some(embedding) => {
                println!("Word: \"{}\"", word);
                println!();

                // Compute activations (dot product with each centroid)
                let mut activations: Vec<(String, f32)> = names
                    .iter()
                    .zip(centroids.iter())
                    .map(|(name, centroid)| {
                        let raw = dot_product(embedding, centroid);
                        (name.clone(), raw)
                    })
                    .collect();

                // Sort by activation (descending)
                activations.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

                // Find threshold for "firing" (top activation * 0.7)
                let threshold = activations.first().map(|(_, v)| v * 0.7).unwrap_or(0.5);

                print_activation_table(&activations, threshold);

                // Interpretation
                println!();
                let top = &activations[0];
                println!(
                    "Interpretation: \"{}\" strongly activates the {} feature detector",
                    word, top.0
                );
            }
            None => {
                println!("Word '{}' not found in embeddings.", word);
            }
        }
    } else {
        // Phrase analysis - show composition
        println!("Phrase: \"{}\"", input);
        println!();

        // Get embeddings for all words
        let mut valid_words = Vec::new();
        let mut valid_embeddings = Vec::new();

        for word in &words {
            let w = word.to_lowercase();
            if let Some(emb) = embeddings.get(&w) {
                valid_words.push(w);
                valid_embeddings.push(emb.clone());
            }
        }

        if valid_embeddings.is_empty() {
            println!("No valid words found in embeddings.");
            return;
        }

        // Show individual word features
        for (i, (word, emb)) in valid_words.iter().zip(valid_embeddings.iter()).enumerate() {
            let activations: Vec<(String, f32)> = names
                .iter()
                .zip(centroids.iter())
                .map(|(name, centroid)| {
                    let raw = dot_product(emb, centroid);
                    (name.clone(), raw)
                })
                .collect();

            let mut sorted = activations.clone();
            sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

            if i > 0 {
                println!();
            }
            println!("\"{}\" features:", word);
            for (name, val) in sorted.iter().take(3) {
                let bar_len = (val.max(0.0).min(1.0) * 15.0) as usize;
                let bar: String = "█".repeat(bar_len);
                println!("  {:<10} {:>5.2}  {}", name, val, bar);
            }
        }

        // Combined embedding (average)
        println!();
        println!("{}", "─".repeat(40));
        println!();
        let mut combined = vec![0.0; EMBEDDING_DIM];
        for emb in &valid_embeddings {
            combined = vector_add(&combined, emb);
        }
        combined = vector_scale(&combined, 1.0 / valid_embeddings.len() as f32);

        let mut combined_activations: Vec<(String, f32)> = names
            .iter()
            .zip(centroids.iter())
            .map(|(name, centroid)| {
                let raw = dot_product(&combined, centroid);
                (name.clone(), raw)
            })
            .collect();
        combined_activations.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        let threshold = combined_activations
            .first()
            .map(|(_, v)| v * 0.7)
            .unwrap_or(0.5);

        println!("Combined (averaged) features:");
        print_activation_table(&combined_activations, threshold);

        println!();
        println!(
            "Interpretation: The phrase blends {} and {} features",
            combined_activations[0].0, combined_activations[1].0
        );
    }
}

// ============================================================================
// DEMO 2: NON-LINEARITY COMPARISON
// ============================================================================

fn nonlinearity_demo(word: &str, embeddings: &Embeddings) {
    let word = word.to_lowercase();
    let embedding = match embeddings.get(&word) {
        Some(e) => e,
        None => {
            println!("Word '{}' not found in embeddings.", word);
            return;
        }
    };

    println!("Word: \"{}\"", word);
    println!();
    println!("Comparing activation functions on feature detections:");
    println!();

    // Build interpretable weights
    let (centroids, names) = build_interpretable_weights(embeddings);

    // Compute raw activations (linear)
    let raw_activations: Vector = centroids
        .iter()
        .map(|centroid| dot_product(embedding, centroid))
        .collect();

    // Apply different activations
    let linear = raw_activations.clone();
    let with_relu = relu_vec(&raw_activations);
    let with_gelu = gelu_vec(&raw_activations);

    // Display comparison
    println!("┌────────────┬──────────┬──────────┬──────────┐");
    println!(
        "│ {:<10} │ {:>8} │ {:>8} │ {:>8} │",
        "Feature", "Linear", "ReLU", "GELU"
    );
    println!("├────────────┼──────────┼──────────┼──────────┤");

    for (i, name) in names.iter().enumerate() {
        let lin = linear[i];
        let rel = with_relu[i];
        let gel = with_gelu[i];

        // Mark negative values that get blocked
        let lin_str = if lin < 0.0 {
            format!("{:>7.2}*", lin)
        } else {
            format!("{:>8.2}", lin)
        };
        let rel_str = format!("{:>8.2}", rel);
        let gel_str = format!("{:>8.2}", gel);

        println!(
            "│ {:<10} │ {} │ {} │ {} │",
            name, lin_str, rel_str, gel_str
        );
    }

    println!("└────────────┴──────────┴──────────┴──────────┘");
    println!();
    println!("* = negative value (blocked by ReLU/GELU)");
    println!();

    // Key insight
    let negative_count = linear.iter().filter(|&&x| x < 0.0).count();
    let blocked_by_relu = with_relu.iter().filter(|&&x| x == 0.0).count();

    println!("Key insight:");
    println!("  • {} features had negative activation (weak/anti-correlation)", negative_count);
    println!(
        "  • ReLU/GELU blocked {} of these, keeping only positive matches",
        blocked_by_relu
    );
    println!("  • This selectivity is WHY non-linearities matter!");
    println!("  • Without them, negative features would 'subtract' from the output");
}

// ============================================================================
// DEMO 3: ATTENTION + MLP PIPELINE
// ============================================================================

fn softmax(scores: &Vector) -> Vector {
    let max_val = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|x| std::f32::consts::E.powf(x - max_val)).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|x| x / sum).collect()
}

fn simple_attention(query: &Vector, keys: &[Vector], values: &[Vector]) -> Vector {
    // Scaled dot-product attention
    let d_k = (query.len() as f32).sqrt();
    let scores: Vector = keys.iter().map(|k| dot_product(query, k) / d_k).collect();
    let weights = softmax(&scores);

    // Weighted sum of values
    let mut output = vec![0.0; values[0].len()];
    for (i, v) in values.iter().enumerate() {
        for (j, val) in v.iter().enumerate() {
            output[j] += weights[i] * val;
        }
    }

    output
}

fn pipeline_demo(sentence: &str, embeddings: &Embeddings) {
    // Parse sentence
    let words: Vec<String> = sentence
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphabetic()).to_lowercase())
        .filter(|w| !w.is_empty())
        .collect();

    if words.len() < 2 {
        println!("Please provide a sentence with at least 2 words.");
        return;
    }

    // Get embeddings
    let mut valid_words = Vec::new();
    let mut valid_embeddings = Vec::new();

    for word in &words {
        if let Some(emb) = embeddings.get(word) {
            valid_words.push(word.clone());
            valid_embeddings.push(emb.clone());
        }
    }

    if valid_embeddings.len() < 2 {
        println!("Not enough valid words found in embeddings.");
        return;
    }

    println!("Sentence: \"{}\"", sentence);
    println!();
    println!("=== Transformer Layer: Attention → MLP ===");
    println!();

    // Build interpretable MLP weights
    let (centroids, names) = build_interpretable_weights(embeddings);

    // Helper to compute and display features
    let compute_features = |emb: &Vector| -> Vec<(String, f32)> {
        let activations: Vector = centroids.iter().map(|c| dot_product(emb, c)).collect();
        let activated = relu_vec(&activations);
        names
            .iter()
            .zip(activated.iter())
            .map(|(n, &v)| (n.clone(), v))
            .collect()
    };

    // Focus on a "target" word (last content word)
    let target_idx = valid_words.len() - 1;
    let target_word = &valid_words[target_idx];
    let target_emb = &valid_embeddings[target_idx];

    println!("Focus word: \"{}\"", target_word);
    println!();

    // BEFORE attention: just the word itself
    println!("BEFORE Attention (word in isolation):");
    let before_features = compute_features(target_emb);
    let mut sorted_before = before_features.clone();
    sorted_before.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    for (name, val) in sorted_before.iter().take(4) {
        let bar_len = (val.max(0.0).min(1.0) * 15.0) as usize;
        let bar: String = "█".repeat(bar_len);
        println!("  {:<10} {:>5.2}  {}", name, val, bar);
    }

    // Run attention: target word attends to all other words
    println!();
    println!("Running Attention (\"{}\" attends to context)...", target_word);

    let context_output = simple_attention(target_emb, &valid_embeddings, &valid_embeddings);

    // Show attention weights
    let d_k = (target_emb.len() as f32).sqrt();
    let scores: Vector = valid_embeddings
        .iter()
        .map(|k| dot_product(target_emb, k) / d_k)
        .collect();
    let weights = softmax(&scores);

    println!();
    println!("  Attention weights:");
    for (i, word) in valid_words.iter().enumerate() {
        let bar_len = (weights[i] * 20.0) as usize;
        let bar: String = "█".repeat(bar_len);
        println!("    {:<12} {:>5.2}  {}", word, weights[i], bar);
    }

    // AFTER attention: contextualized representation
    println!();
    println!("AFTER Attention (with context from other words):");
    let after_features = compute_features(&context_output);
    let mut sorted_after = after_features.clone();
    sorted_after.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    for (name, val) in sorted_after.iter().take(4) {
        let bar_len = (val.max(0.0).min(1.0) * 15.0) as usize;
        let bar: String = "█".repeat(bar_len);
        println!("  {:<10} {:>5.2}  {}", name, val, bar);
    }

    // Show what changed
    println!();
    println!("{}", "─".repeat(45));
    println!();
    println!("Feature Changes (After - Before):");

    let mut changes: Vec<(String, f32, f32, f32)> = Vec::new();
    for name in &names {
        let before = sorted_before.iter().find(|(n, _)| n == name).map(|(_, v)| *v).unwrap_or(0.0);
        let after = sorted_after.iter().find(|(n, _)| n == name).map(|(_, v)| *v).unwrap_or(0.0);
        let delta = after - before;
        changes.push((name.clone(), before, after, delta));
    }

    changes.sort_by(|a, b| b.3.abs().partial_cmp(&a.3.abs()).unwrap());

    for (name, before, after, delta) in changes.iter().take(4) {
        let arrow = if *delta > 0.05 {
            "↑"
        } else if *delta < -0.05 {
            "↓"
        } else {
            "→"
        };
        println!(
            "  {:<10} {:>5.2} → {:>5.2}  ({:+.2}) {}",
            name, before, after, delta, arrow
        );
    }

    // Interpretation
    println!();
    let biggest_increase = changes.iter().find(|(_, _, _, d)| *d > 0.05);
    let biggest_decrease = changes.iter().find(|(_, _, _, d)| *d < -0.05);

    if let Some((name, _, _, delta)) = biggest_increase {
        println!(
            "Key insight: Context increased {} feature by {:.2}!",
            name, delta
        );
    }
    if let Some((name, _, _, delta)) = biggest_decrease {
        println!(
            "            Context decreased {} feature by {:.2}",
            name, delta.abs()
        );
    }
    if biggest_increase.is_none() && biggest_decrease.is_none() {
        println!("Key insight: Context had minimal effect on feature activations");
    }
}

// ============================================================================
// HELP
// ============================================================================

fn print_help() {
    println!("MLP PLAYGROUND - Educational Feature Detection Demo");
    println!("====================================================");
    println!();
    println!("This tool demonstrates how MLP layers in transformers work as");
    println!("'feature detectors' using interpretable semantic neurons.");
    println!();
    println!("USAGE:");
    println!("  cargo run -- <command> <args>");
    println!();
    println!("COMMANDS:");
    println!();
    println!("  feature-demo <word>        Show which semantic features a word activates");
    println!("  feature-demo \"<phrase>\"    Show feature composition for multiple words");
    println!();
    println!("  nonlinearity-demo <word>   Compare Linear vs ReLU vs GELU activations");
    println!();
    println!("  pipeline \"<sentence>\"      Show Attention → MLP pipeline in action");
    println!();
    println!("EXAMPLES:");
    println!("  cargo run -- feature-demo cat");
    println!("  cargo run -- feature-demo \"happy cat\"");
    println!("  cargo run -- nonlinearity-demo running");
    println!("  cargo run -- pipeline \"The happy cat sat quietly\"");
    println!();
    println!("SEMANTIC CATEGORIES (our 'neurons'):");
    for cat in CATEGORIES {
        println!(
            "  {:<10} {}",
            cat.name,
            cat.seed_words[..5].join(", ") + ", ..."
        );
    }
}

// ============================================================================
// MAIN
// ============================================================================

fn main() {
    let args: Vec<String> = std::env::args().collect();

    if args.len() < 2 {
        print_help();
        return;
    }

    let command = &args[1];

    // Handle help
    if command == "help" || command == "--help" || command == "-h" {
        print_help();
        return;
    }

    // All other commands need embeddings
    println!();
    let embeddings = load_glove_embeddings(GLOVE_PATH);

    match command.as_str() {
        "feature-demo" => {
            if args.len() < 3 {
                println!("Usage: cargo run -- feature-demo <word or phrase>");
                return;
            }
            let input = args[2..].join(" ");
            feature_demo(&input, &embeddings);
        }
        "nonlinearity-demo" => {
            if args.len() < 3 {
                println!("Usage: cargo run -- nonlinearity-demo <word>");
                return;
            }
            nonlinearity_demo(&args[2], &embeddings);
        }
        "pipeline" => {
            if args.len() < 3 {
                println!("Usage: cargo run -- pipeline \"<sentence>\"");
                return;
            }
            let sentence = args[2..].join(" ");
            pipeline_demo(&sentence, &embeddings);
        }
        _ => {
            println!("Unknown command: {}", command);
            println!();
            print_help();
        }
    }

    println!();
}
