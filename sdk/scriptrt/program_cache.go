// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package scriptrt

import (
	"container/list"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"runtime"
	"strings"
	"sync"
	"weak"

	"golang.org/x/sync/singleflight"

	"github.com/dsx-ai-factory/remediation-orchestrator/third_party/starlark-go/starlark"
	"github.com/dsx-ai-factory/remediation-orchestrator/third_party/starlark-go/syntax"
)

const (
	defaultProgramCacheMaxVariants = 128
	defaultProgramCacheMaxBytes    = 16 << 20 // 16 MiB
)

// sharedPrograms shares compiled *starlark.Program instances across LoadScript
// root and dependency sessions so concurrent runs reuse immutable bytecode.
var sharedPrograms = newProgramCache(defaultProgramCacheMaxVariants, defaultProgramCacheMaxBytes)

type programCacheKey [sha256.Size]byte

func programCacheKeyFor(name, contents string) programCacheKey {
	h := sha256.New()
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(name)))
	_, _ = h.Write(lenBuf[:])
	_, _ = io.WriteString(h, name)
	_, _ = io.WriteString(h, contents)
	var key programCacheKey
	h.Sum(key[:0])
	return key
}

type compiledProgram struct {
	program     *starlark.Program
	boundTrue   []string
	boundFalse  []string
	approxBytes int
}

func (cp *compiledProgram) matches(predeclared starlark.StringDict) bool {
	for _, name := range cp.boundTrue {
		if !predeclared.Has(name) {
			return false
		}
	}
	for _, name := range cp.boundFalse {
		if predeclared.Has(name) {
			return false
		}
	}
	return true
}

type programCleanupArg struct {
	cache weak.Pointer[programCache]
	key   programCacheKey
	wp    weak.Pointer[compiledProgram]
}

type programCache struct {
	mu          sync.Mutex
	maxVariants int
	maxBytes    int
	weakIndex   map[programCacheKey][]weak.Pointer[compiledProgram]
	lruEntries  map[*compiledProgram]*list.Element
	lru         list.List
	lruBytes    int
	sf          singleflight.Group
	compileFn   func(name, contents string, parsed *syntax.File, predeclared starlark.StringDict) (*compiledProgram, error)
}

func newProgramCache(maxVariants, maxBytes int) *programCache {
	return &programCache{
		maxVariants: maxVariants,
		maxBytes:    maxBytes,
		weakIndex:   make(map[programCacheKey][]weak.Pointer[compiledProgram]),
		lruEntries:  make(map[*compiledProgram]*list.Element),
		compileFn:   compileProgram,
	}
}

func (c *programCache) hasKey(key programCacheKey) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	wps, _ := c.compactBucketLocked(key, weak.Pointer[compiledProgram]{}, nil)
	return len(wps) > 0
}

func (c *programCache) getOrCompile(
	key programCacheKey,
	name, contents string,
	parsed *syntax.File,
	predeclared starlark.StringDict,
	pin bool,
) (*compiledProgram, error) {
	if cp := c.lookup(key, predeclared, pin); cp != nil {
		return cp, nil
	}

	sfKey := string(key[:])
	ran := false
	//workflowcheck:ignore singleflight deduplicates pure deterministic Starlark compilation across goroutines
	res, err, _ := c.sf.Do(sfKey, func() (any, error) {
		ran = true
		return c.compileAndStore(key, name, contents, parsed, predeclared, pin)
	})
	if err != nil {
		var sErr syntax.Error
		if ran || errors.As(err, &sErr) {
			return nil, err
		}
		// Resolution depends on predeclared bindings; fall back directly under
		// ours without re-entering singleflight so concurrent resolve errors do
		// not serialize into a convoy.
		return c.compileAndStore(key, name, contents, parsed, predeclared, pin)
	}

	cp := res.(*compiledProgram)
	if ran || cp.matches(predeclared) {
		if !ran && pin {
			c.touch(cp)
		}
		return cp, nil
	}

	// Leader compiled a variant for a different binding profile (e.g. universal
	// shadowing); compile directly under ours without re-entering singleflight.
	return c.compileAndStore(key, name, contents, parsed, predeclared, pin)
}

func (c *programCache) compileAndStore(
	key programCacheKey,
	name, contents string,
	parsed *syntax.File,
	predeclared starlark.StringDict,
	pin bool,
) (*compiledProgram, error) {
	if cp := c.lookup(key, predeclared, pin); cp != nil {
		return cp, nil
	}
	cp, err := c.compileFn(name, contents, parsed, predeclared)
	if err != nil {
		return nil, err
	}
	return c.store(key, cp, predeclared, pin), nil
}

func (c *programCache) lookup(key programCacheKey, predeclared starlark.StringDict, pin bool) *compiledProgram {
	c.mu.Lock()
	defer c.mu.Unlock()

	_, match := c.compactBucketLocked(key, weak.Pointer[compiledProgram]{}, predeclared)
	if match != nil && pin {
		c.touchLocked(match)
	}
	return match
}

func (c *programCache) store(key programCacheKey, cp *compiledProgram, predeclared starlark.StringDict, pin bool) *compiledProgram {
	c.mu.Lock()
	defer c.mu.Unlock()

	wps, existing := c.compactBucketLocked(key, weak.Pointer[compiledProgram]{}, predeclared)
	if existing != nil {
		if pin {
			c.touchLocked(existing)
		}
		return existing
	}

	wp := weak.Make(cp)
	c.weakIndex[key] = append(wps, wp)
	runtime.AddCleanup(cp, cleanupProgramVariant, programCleanupArg{
		cache: weak.Make(c),
		key:   key,
		wp:    wp,
	})
	if pin {
		c.touchLocked(cp)
	}
	return cp
}

func (c *programCache) touch(cp *compiledProgram) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.touchLocked(cp)
}

func (c *programCache) touchLocked(cp *compiledProgram) {
	if c.maxVariants <= 0 || c.maxBytes <= 0 || cp.approxBytes > c.maxBytes {
		return
	}
	if elem, ok := c.lruEntries[cp]; ok {
		c.lru.MoveToFront(elem)
		return
	}

	for c.lru.Len() >= c.maxVariants || (c.lru.Len() > 0 && c.lruBytes+cp.approxBytes > c.maxBytes) {
		oldest := c.lru.Back()
		evicted := oldest.Value.(*compiledProgram)
		delete(c.lruEntries, evicted)
		c.lru.Remove(oldest)
		c.lruBytes -= evicted.approxBytes
	}
	c.lruEntries[cp] = c.lru.PushFront(cp)
	c.lruBytes += cp.approxBytes
}

// compactBucketLocked removes dead weak pointers (and drop if non-zero) from key's
// bucket. When matchPredeclared is non-nil it returns the first live matching variant.
func (c *programCache) compactBucketLocked(
	key programCacheKey,
	drop weak.Pointer[compiledProgram],
	matchPredeclared starlark.StringDict,
) ([]weak.Pointer[compiledProgram], *compiledProgram) {
	wps := c.weakIndex[key]
	if len(wps) == 0 {
		return nil, nil
	}

	var match *compiledProgram
	n := 0
	for _, wp := range wps {
		if wp == drop {
			continue
		}
		cp := wp.Value()
		if cp == nil {
			continue
		}
		wps[n] = wp
		n++
		if match == nil && matchPredeclared != nil && cp.matches(matchPredeclared) {
			match = cp
		}
	}
	if n == 0 {
		delete(c.weakIndex, key)
		return nil, nil
	}
	if n < len(wps) {
		clear(wps[n:])
		wps = wps[:n]
		c.weakIndex[key] = wps
	}
	return wps, match
}

func cleanupProgramVariant(arg programCleanupArg) {
	c := arg.cache.Value()
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.compactBucketLocked(arg.key, arg.wp, nil)
}

func compileProgram(name, contents string, parsed *syntax.File, predeclared starlark.StringDict) (*compiledProgram, error) {
	f := parsed
	if f == nil {
		var err error
		f, err = fileOptions.Parse(strings.Clone(name), contents, 0)
		if err != nil {
			return nil, err
		}
	}

	var boundTrue, boundFalse []string
	// resolve.File caches each resolved predeclared/universal name in r.predeclared,
	// so isPredeclared runs at most once per unique identifier on valid compiles.
	// Recording both true and false results prevents reusing a universe-bound
	// variant when a later session shadows a universal name in predeclared.
	isPredeclared := func(id string) bool {
		if predeclared.Has(id) {
			boundTrue = append(boundTrue, id)
			return true
		}
		boundFalse = append(boundFalse, id)
		return false
	}

	prog, err := starlark.FileProgram(f, isPredeclared)
	if err != nil {
		return nil, err
	}

	return &compiledProgram{
		program:     prog,
		boundTrue:   boundTrue,
		boundFalse:  boundFalse,
		approxBytes: len(name) + len(contents),
	}, nil
}

func formatParseError(contents string, err error) error {
	var pErr syntax.Error
	if errors.As(err, &pErr) {
		splitScript := strings.Split(contents, "\n")
		if pErr.Pos.Line >= 1 && int(pErr.Pos.Line) <= len(splitScript) {
			return fmt.Errorf("error parsing script on line %d : %q, %w", pErr.Pos.Line, splitScript[pErr.Pos.Line-1], pErr)
		}
	}
	return fmt.Errorf("error parsing script: %w", err)
}
