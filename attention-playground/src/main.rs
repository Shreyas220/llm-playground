use std::collections::HashMap;
use std::f32::consts::E;
use std::fs::File;
use std::io::{BufRead, BufReader};

// Simple type aliases
type Vector = Vec<f32>;
type Matrix = Vec<Vector>;
type Embeddings = HashMap<String, Vector>;

const EMBEDDING_DIM: usize = 50;
const GLOVE_PATH: &str = "data/glove.6B.50d.txt";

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

fn dot_product(a: &Vector, b: &Vector) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn softmax(scores: &Vector) -> Vector {
    let max_val = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|x| E.powf(x - max_val)).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|x| x / sum).collect()
}

#[allow(dead_code)]
fn cosine_similarity(a: &Vector, b: &Vector) -> f32 {
    let dot = dot_product(a, b);
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        0.0
    } else {
        dot / (norm_a * norm_b)
    }
}

fn entropy(weights: &Vector) -> f32 {
    -weights
        .iter()
        .filter(|&&p| p > 1e-10)
        .map(|&p| p * p.ln())
        .sum::<f32>()
}

fn max_entropy(n: usize) -> f32 {
    (n as f32).ln()
}

fn sparsity(weights: &Vector, threshold: f32) -> f32 {
    let below = weights.iter().filter(|&&w| w < threshold).count();
    below as f32 / weights.len() as f32 * 100.0
}

fn max_attention_info(weights: &Vector, tokens: &[String]) -> (String, f32) {
    let (idx, &max_w) = weights
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap();
    (tokens[idx].clone(), max_w)
}

fn scaled_dot_product_attention(
    query: &Vector,
    keys: &Matrix,
    values: &Matrix,
    d_k: f32,
    tokens: &[String],
    query_token: &str,
    query_idx: usize,
    mask_self: bool,
    verbose: bool,
) -> (Vector, Vector) {
    // Step 1: Calculate attention scores (Q · K)
    let scores: Vector = keys.iter().map(|k| dot_product(query, k)).collect();

    // Step 2: Scale by √d_k
    let mut scaled: Vector = scores.iter().map(|s| s / d_k.sqrt()).collect();

    // Optional: Mask self-attention (set self score to -infinity)
    if mask_self {
        scaled[query_idx] = f32::NEG_INFINITY;
    }

    // Step 3: Softmax → attention weights
    let weights = softmax(&scaled);

    if verbose {
        println!("\n  Attention weights for '{}':", query_token);
        for (i, token) in tokens.iter().enumerate() {
            let bar_len = (weights[i] * 30.0) as usize;
            let bar: String = "█".repeat(bar_len);
            println!("    {:<12} {:.4}  {}", token, weights[i], bar);
        }
    }

    // Step 4: Weighted sum of values
    let mut output = vec![0.0; values[0].len()];
    for (i, v) in values.iter().enumerate() {
        for (j, val) in v.iter().enumerate() {
            output[j] += weights[i] * val;
        }
    }

    (output, weights)
}

fn run_attention(
    sentence: &str,
    embeddings: &Embeddings,
    verbose: bool,
    mask_self: bool,
) -> Option<(Vec<String>, Matrix, Matrix)> {
    // Tokenize (simple whitespace split, lowercase)
    let tokens: Vec<String> = sentence
        .to_lowercase()
        .split_whitespace()
        .map(|s| s.chars().filter(|c| c.is_alphabetic()).collect::<String>())
        .filter(|s| !s.is_empty())
        .collect();

    if tokens.is_empty() {
        println!("❌ No valid tokens found");
        return None;
    }

    // Get embeddings for each token
    let mut token_embeddings: Matrix = vec![];
    let mut valid_tokens: Vec<String> = vec![];
    let mut missing: Vec<String> = vec![];

    for token in &tokens {
        if let Some(emb) = embeddings.get(token) {
            token_embeddings.push(emb.clone());
            valid_tokens.push(token.clone());
        } else {
            missing.push(token.clone());
        }
    }

    if !missing.is_empty() {
        println!("Unknown words (skipped): {:?}", missing);
    }

    if valid_tokens.is_empty() {
        println!("❌ No known words in sentence");
        return None;
    }

    let d_k = EMBEDDING_DIM as f32;

    let keys = &token_embeddings;
    let values = &token_embeddings;

    // Run attention for each token
    let mut outputs: Matrix = vec![];
    let mut all_weights: Matrix = vec![];

    for (i, query) in token_embeddings.iter().enumerate() {
        println!("Token '{}' attending to sequence:", valid_tokens[i]);

        let (output, weights) = scaled_dot_product_attention(
            query,
            keys,
            values,
            d_k,
            &valid_tokens,
            &valid_tokens[i],
            i,
            mask_self,
            verbose,
        );

        outputs.push(output);
        all_weights.push(weights);
    }

    Some((valid_tokens, outputs, all_weights))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();

    println!("ATTENTION MECHANISM POC with GloVe Embeddings");

    // Load embeddings
    let embeddings = load_glove_embeddings(GLOVE_PATH);

    if args.len() > 1 {
        let _ = args[1..].join(" ");

        let mask_self = args.iter().any(|a| a == "--no-self");
        let sentence = args[1..]
            .iter()
            .filter(|a| *a != "--no-self")
            .cloned()
            .collect::<Vec<String>>()
            .join(" ");

        if mask_self {
            println!("\nSelf-attention DISABLED");
        }

        println!("\nAnalyzing: \"{}\"", sentence);
        run_attention(&sentence, &embeddings, true, mask_self);
        println!("\nDone");
        return;
    }
}
