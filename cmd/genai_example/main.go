package main

import (
	"bufio"
	"flag"
	"fmt"
	"log"
	"os"
	"strings"

	"github.com/yourorg/onnxruntime-genai-go/genai"
)

func main() {
	defer genai.Shutdown()

	modelDir := flag.String("model", "", "Path to model config directory (contains config.json)")
	prompt := flag.String("prompt", "Hello, my name is", "Prompt text")
	maxTokens := flag.Int("max_tokens", 64, "Maximum tokens to generate")
	temp := flag.Float64("temperature", 0.7, "Sampling temperature")
	topk := flag.Float64("top_k", 50, "Top-k sampling")
	contextLen := flag.Int("context_length", 4096, "Model context length (a.k.a. window size); must be > 0 and match model capabilities")
	flag.Parse()

	if *modelDir == "" {
		fmt.Println("Usage: genai_example -model <path-to-model-config> [-prompt <text>]")
		fmt.Println("Hint: On Windows, set ORT_GENAI_INCLUDE and ORT_GENAI_LIB to locate headers/libs for CGO.")
		os.Exit(2)
	}

	model, err := genai.NewModel(*modelDir)
	if err != nil {
		log.Fatalf("create model: %v", err)
	}
	defer model.Close()

	tok, err := genai.NewTokenizer(model)
	if err != nil {
		log.Fatalf("create tokenizer: %v", err)
	}
	defer tok.Close()

	params, err := genai.NewGeneratorParams(model, 1)
	if err != nil {
		log.Fatalf("create params: %v", err)
	}
	defer params.Close()

	// Common sampling controls
	if err := params.SetSearchNumber("temperature", float32(*temp)); err != nil {
		log.Fatalf("set temperature: %v", err)
	}
	if err := params.SetSearchNumber("top_k", float32(*topk)); err != nil {
		log.Fatalf("set top_k: %v", err)
	}
	// Set model context length explicitly to satisfy runtime requirement
	if *contextLen <= 0 {
		log.Fatalf("context_length must be > 0; got %d", *contextLen)
	}
	if err := params.SetSearchNumber("model_context_length", float32(*contextLen)); err != nil {
		log.Fatalf("set model_context_length: %v", err)
	}

	gen, err := genai.NewGenerator(model, params)
	if err != nil {
		log.Fatalf("create generator: %v", err)
	}
	defer gen.Close()

	if err := gen.AppendText(tok, *prompt); err != nil {
		log.Fatalf("append prompt: %v", err)
	}

	// Generate tokens
	tokens := make([]int32, 0, *maxTokens)
	for i := 0; i < *maxTokens; i++ {
		t, done, err := gen.GenerateNextToken()
		if err != nil {
			log.Fatalf("generate: %v", err)
		}
		tokens = append(tokens, t)
		if done {
			break
		}
	}

	text, err := tok.Detokenize(tokens)
	if err != nil {
		log.Fatalf("decode: %v", err)
	}

	// Nicely print with the prompt prefix deduped
	out := strings.TrimPrefix(text, *prompt)
	w := bufio.NewWriter(os.Stdout)
	defer w.Flush()
	fmt.Fprintln(w, out)
}
