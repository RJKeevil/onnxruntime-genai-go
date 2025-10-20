// Package genai provides Go language bindings for the ONNX Runtime Generative AI C API (ort_genai_c.h).
//
// These bindings are intentionally minimal and focus on common text generation operations.
// They require a built ort-genai shared library and the C headers available locally.
//
// Build configuration (Windows):
//   Set the following environment variables before building:
//     ORT_GENAI_INCLUDE: Path to the directory containing ort_genai_c.h (e.g. E:\\code\\onnxruntime-genai\\src)
//     ORT_GENAI_LIB:     Path to directory containing the import library for the DLL (e.g. ort-genai.lib)
//
// Example (PowerShell):
//   $env:ORT_GENAI_INCLUDE = "E:\\code\\onnxruntime-genai\\src"
//   $env:ORT_GENAI_LIB = "E:\\path\\to\\lib"
//   go build ./...
//
// Note: The exact library name may vary depending on how you build onnxruntime-genai. By default we try `-lort-genai`.
//       If your import library has a different base name, set CGO_LDFLAGS, e.g.:
//         $env:CGO_LDFLAGS = "-LE:\\path\\to\\lib -lort-genai"
package genai

/*
#include <stdlib.h>
#include <stdint.h>
#include "ort_genai_c.h"

// helper to free OgaResult and return the const char* message without lifetime issues is not provided by C API.
// We only expose message pointer and let Go copy it before destroying the result.

// Helper wrapper for bool-returning functions where Go needs int.
static inline int OgaGenerator_IsDone_Int(OgaGenerator* g) {
    return OgaGenerator_IsDone(g) ? 1 : 0;
}
*/
import "C"

import (
	"errors"
	"unsafe"
)

// Model wraps OgaModel*
type Model struct{ ptr *C.OgaModel }

// Tokenizer wraps OgaTokenizer*
type Tokenizer struct{ ptr *C.OgaTokenizer }

// Generator wraps OgaGenerator*
type Generator struct{ ptr *C.OgaGenerator }

// GeneratorParams wraps OgaGeneratorParams*
type GeneratorParams struct{ ptr *C.OgaGeneratorParams }

// ResultError converts an OgaResult* into a Go error. Returns nil if result is NULL.
func ResultError(res *C.OgaResult) error {
	if res == nil {
		return nil
	}
	msg := C.OgaResultGetError(res)
	var s string
	if msg != nil {
		s = C.GoString(msg)
	}
	C.OgaDestroyResult(res)
	if s == "" {
		return errors.New("onnxruntime-genai: unknown error")
	}
	return errors.New(s)
}

// Shutdown calls OgaShutdown. Call this once on process exit to cleanly shutdown.
func Shutdown() { C.OgaShutdown() }

// SetLogBool sets a logging option to a boolean value.
// Note: Some ort_genai_c.h versions do not export OgaSetLogBool.
// To maintain compatibility we map booleans to string values "1"/"0"
// and call OgaSetLogString instead.
func SetLogBool(name string, value bool) error {
	cname := C.CString(name)
	defer C.free(unsafe.Pointer(cname))
	var cval *C.char
	if value {
		cval = C.CString("1")
	} else {
		cval = C.CString("0")
	}
	defer C.free(unsafe.Pointer(cval))
	return ResultError(C.OgaSetLogString(cname, cval))
}

// SetLogString sets a logging option to a string value.
func SetLogString(name, value string) error {
	cname := C.CString(name)
	cval := C.CString(value)
	defer C.free(unsafe.Pointer(cname))
	defer C.free(unsafe.Pointer(cval))
	return ResultError(C.OgaSetLogString(cname, cval))
}

// NewModel loads a model using a path to a config.json (model.json) file that describes the model.
func NewModel(configPath string) (*Model, error) {
	cpath := C.CString(configPath)
	defer C.free(unsafe.Pointer(cpath))
	var m *C.OgaModel
	if err := ResultError(C.OgaCreateModel(cpath, &m)); err != nil {
		return nil, err
	}
	return &Model{ptr: m}, nil
}

// Close releases model resources.
func (m *Model) Close() error {
	if m == nil || m.ptr == nil {
		return nil
	}
	C.OgaDestroyModel(m.ptr)
	m.ptr = nil
	return nil
}

// NewTokenizer creates a tokenizer for a model.
func NewTokenizer(m *Model) (*Tokenizer, error) {
	if m == nil || m.ptr == nil {
		return nil, errors.New("model is nil")
	}
	var t *C.OgaTokenizer
	if err := ResultError(C.OgaCreateTokenizer(m.ptr, &t)); err != nil {
		return nil, err
	}
	return &Tokenizer{ptr: t}, nil
}

// Close releases tokenizer resources.
func (t *Tokenizer) Close() error {
	if t == nil || t.ptr == nil {
		return nil
	}
	C.OgaDestroyTokenizer(t.ptr)
	t.ptr = nil
	return nil
}

// NewGeneratorParams allocates generator parameters bound to a model and batch size.
func NewGeneratorParams(m *Model, batchSize int32) (*GeneratorParams, error) {
	if m == nil || m.ptr == nil {
		return nil, errors.New("model is nil")
	}
	var gp *C.OgaGeneratorParams
	if err := ResultError(C.OgaCreateGeneratorParams(m.ptr, &gp)); err != nil {
		return nil, err
	}
	// Note: Batch size is inferred from input sequences appended to the generator.
	_ = batchSize // currently unused in params
	return &GeneratorParams{ptr: gp}, nil
}

// Close releases generator params resources.
func (p *GeneratorParams) Close() error {
	if p == nil || p.ptr == nil {
		return nil
	}
	C.OgaDestroyGeneratorParams(p.ptr)
	p.ptr = nil
	return nil
}

// SetSearchNumber sets sampling parameters (e.g., top_k) as number.
// name is a string key like "top_k", "top_p", "temperature" etc.
func (p *GeneratorParams) SetSearchNumber(name string, val float32) error {
	if p == nil || p.ptr == nil {
		return errors.New("params is nil")
	}
	cname := C.CString(name)
	defer C.free(unsafe.Pointer(cname))
	return ResultError(C.OgaGeneratorParamsSetSearchNumber(p.ptr, cname, C.double(val)))
}

// AppendTokens appends raw token ids to the generator input (for batch size 1).
func (g *Generator) AppendTokens(tokens []int32) error {
	if g == nil || g.ptr == nil {
		return errors.New("generator is nil")
	}
	if len(tokens) == 0 {
		return nil
	}
	ctokens := make([]C.int32_t, len(tokens))
	for i, v := range tokens {
		ctokens[i] = C.int32_t(v)
	}
	return ResultError(C.OgaGenerator_AppendTokens(g.ptr, (*C.int32_t)(unsafe.Pointer(&ctokens[0])), C.size_t(len(tokens))))
}

// AppendText encodes the given text using the tokenizer and appends it to the generator as input tokens (batch size 1).
func (g *Generator) AppendText(tok *Tokenizer, text string) error {
	if g == nil || g.ptr == nil {
		return errors.New("generator is nil")
	}
	if tok == nil || tok.ptr == nil {
		return errors.New("tokenizer is nil")
	}
	var seqs *C.OgaSequences
	if err := ResultError(C.OgaCreateSequences(&seqs)); err != nil {
		return err
	}
	defer C.OgaDestroySequences(seqs)
	cstr := C.CString(text)
	defer C.free(unsafe.Pointer(cstr))
	if err := ResultError(C.OgaTokenizerEncode(tok.ptr, cstr, seqs)); err != nil {
		return err
	}
	return ResultError(C.OgaGenerator_AppendTokenSequences(g.ptr, seqs))
}

// NewGenerator creates a generator bound to the model with parameters.
func NewGenerator(m *Model, p *GeneratorParams) (*Generator, error) {
	if m == nil || m.ptr == nil {
		return nil, errors.New("model is nil")
	}
	if p == nil || p.ptr == nil {
		return nil, errors.New("params is nil")
	}
	var g *C.OgaGenerator
	if err := ResultError(C.OgaCreateGenerator(m.ptr, p.ptr, &g)); err != nil {
		return nil, err
	}
	return &Generator{ptr: g}, nil
}

// Close releases generator resources.
func (g *Generator) Close() error {
	if g == nil || g.ptr == nil {
		return nil
	}
	C.OgaDestroyGenerator(g.ptr)
	g.ptr = nil
	return nil
}

// GenerateNextToken steps the generator by one token. Returns the token id and whether generation is done.
func (g *Generator) GenerateNextToken() (token int32, done bool, err error) {
	if g == nil || g.ptr == nil {
		return 0, true, errors.New("generator is nil")
	}
	if err := ResultError(C.OgaGenerator_GenerateNextToken(g.ptr)); err != nil {
		return 0, true, err
	}
	var next *C.int32_t
	var count C.size_t
	if err := ResultError(C.OgaGenerator_GetNextTokens(g.ptr, (**C.int32_t)(unsafe.Pointer(&next)), &count)); err != nil {
		return 0, true, err
	}
	if count == 0 || next == nil {
		return 0, false, nil
	}
	idone := C.OgaGenerator_IsDone_Int(g.ptr)
	done = idone != 0
	return int32(*next), done, nil
}

// Detokenize converts a token sequence to string using the tokenizer.
func (t *Tokenizer) Detokenize(tokens []int32) (string, error) {
	if t == nil || t.ptr == nil {
		return "", errors.New("tokenizer is nil")
	}
	if len(tokens) == 0 {
		return "", nil
	}
	ctokens := make([]C.int32_t, len(tokens))
	for i, v := range tokens {
		ctokens[i] = C.int32_t(v)
	}
	var out *C.char
	if err := ResultError(C.OgaTokenizerDecode(t.ptr, (*C.int32_t)(unsafe.Pointer(&ctokens[0])), C.size_t(len(tokens)), (**C.char)(unsafe.Pointer(&out)))); err != nil {
		return "", err
	}
	defer C.OgaDestroyString(out)
	return C.GoString(out), nil
}
