//go:build cgo
// +build cgo

package genai

import (
	"fmt"
	"os"
	"strings"
	"testing"
)

// TestGenerateBasic is an integration test that runs only when a model is provided via
// environment variable GENAI_MODEL_DIR. It loads the model, asks a simple question,
// generates a short answer, and verifies that some text is produced.
//
// This test is intended to run on Windows or Linux. You must ensure the following
// are configured for CGO to locate headers and libraries unless installed system-wide:
//   - ORT_GENAI_INCLUDE: path to directory containing ort_genai_c.h
//   - ORT_GENAI_LIB:     path to directory containing the native library to link (e.g. ort-genai)
//   - The corresponding DLL/.so is available on PATH/LD_LIBRARY_PATH or next to the test binary.
func TestGenerateBasic(t *testing.T) {
	modelDir := os.Getenv("GENAI_MODEL_DIR")
	if strings.TrimSpace(modelDir) == "" {
		t.Skip("skipping: set GENAI_MODEL_DIR to a model config directory to run this integration test")
	}

	defer Shutdown()

	model, err := NewModel(modelDir)
	if err != nil {
		fmt.Println(err)
		t.Fatalf("NewModel failed: %v\nEnsure ORT_GENAI_INCLUDE and ORT_GENAI_LIB are set appropriately and the native library is discoverable.", err)
	}
	defer func() {
		_ = model.Close()
	}()

	tok, err := NewTokenizer(model)
	if err != nil {
		t.Fatalf("NewTokenizer failed: %v", err)
	}
	defer func() { _ = tok.Close() }()

	params, err := NewGeneratorParams(model, 1)
	if err != nil {
		t.Fatalf("NewGeneratorParams failed: %v", err)
	}
	defer func() { _ = params.Close() }()

	if err := params.SetSearchNumber("temperature", 0); err != nil {
		t.Fatalf("SetSearchNumber temperature failed: %v", err)
	}

	gen, err := NewGenerator(model, params)
	if err != nil {
		t.Fatalf("NewGenerator failed: %v", err)
	}
	defer func() { _ = gen.Close() }()

	prompt := "Question: What is 2+2? Answer:"
	if err := gen.AppendText(tok, prompt); err != nil {
		t.Fatalf("AppendText failed: %v", err)
	}

	// Generate up to 64 tokens or until done.
	var tokens []int32
	for i := 0; i < 64; i++ {
		tokID, done, err := gen.GenerateNextToken()
		if err != nil {
			t.Fatalf("GenerateNextToken failed at step %d: %v", i, err)
		}
		tokens = append(tokens, tokID)
		if done {
			break
		}
	}

	out, err := tok.Detokenize(tokens)
	if err != nil {
		t.Fatalf("Detokenize failed: %v", err)
	}

	out = strings.TrimSpace(strings.TrimPrefix(out, prompt))

	if out == "" {
		t.Fatalf("expected non-empty model output")
	}

	t.Logf("Model answer: %q", out)
}
