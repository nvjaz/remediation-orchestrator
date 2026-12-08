// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package scriptrt

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"weak"

	"github.com/neilotoole/slogt"
	"go.temporal.io/sdk/testsuite"
	"go.temporal.io/sdk/workflow"

	"github.com/dsx-ai-factory/remediation-orchestrator/third_party/starlark-go/starlark"
	"github.com/dsx-ai-factory/remediation-orchestrator/third_party/starlark-go/syntax"
)

func hasWeakEntry(c *programCache, name, contents string) bool {
	key := programCacheKeyFor(name, contents)
	c.mu.Lock()
	defer c.mu.Unlock()
	_, ok := c.weakIndex[key]
	return ok
}

func isPinnedInLRU(c *programCache, cp *compiledProgram) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	_, ok := c.lruEntries[cp]
	return ok
}

func lruStats(c *programCache) (count, bytes int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.lru.Len(), c.lruBytes
}

func TestProgramCache_UniversalShadowingCreatesDistinctVariant(t *testing.T) {
	cache := newProgramCache(defaultProgramCacheMaxVariants, defaultProgramCacheMaxBytes)
	var compiles atomic.Int32
	cache.compileFn = func(name, contents string, parsed *syntax.File, predeclared starlark.StringDict) (*compiledProgram, error) {
		compiles.Add(1)
		return compileProgram(name, contents, parsed, predeclared)
	}

	const scriptName = "shadow.star"
	const scriptContents = `
def measure(xs):
    return len(xs)

result_val = measure([1, 2, 3])
`
	key := programCacheKeyFor(scriptName, scriptContents)

	// First compile with no predeclared "len" binds len to starlark.Universe.
	plainPredeclared := starlark.StringDict{}
	cp1, err := cache.getOrCompile(key, scriptName, scriptContents, nil, plainPredeclared, true)
	if err != nil {
		t.Fatalf("first getOrCompile failed: %v", err)
	}
	g1, err := cp1.program.Init(&starlark.Thread{Name: "plain"}, plainPredeclared)
	if err != nil {
		t.Fatalf("plain Init failed: %v", err)
	}
	if got := g1["result_val"].String(); got != "3" {
		t.Fatalf("plain result_val = %s, want 3", got)
	}

	// Second compile with a predeclared "len" shadowing starlark.Universe must NOT
	// reuse cp1; it must compile and cache a distinct variant.
	customLen := starlark.NewBuiltin("len", func(*starlark.Thread, *starlark.Builtin, starlark.Tuple, []starlark.Tuple) (starlark.Value, error) {
		return starlark.MakeInt(999), nil
	})
	shadowedPredeclared := starlark.StringDict{"len": customLen}
	cp2, err := cache.getOrCompile(key, scriptName, scriptContents, nil, shadowedPredeclared, true)
	if err != nil {
		t.Fatalf("shadowed getOrCompile failed: %v", err)
	}
	if cp2 == cp1 {
		t.Fatal("shadowed predeclared bindings reused universe-bound variant")
	}
	g2, err := cp2.program.Init(&starlark.Thread{Name: "shadowed"}, shadowedPredeclared)
	if err != nil {
		t.Fatalf("shadowed Init failed: %v", err)
	}
	if got := g2["result_val"].String(); got != "999" {
		t.Fatalf("shadowed result_val = %s, want 999", got)
	}

	// Subsequent lookups for either binding profile must hit their cached variants.
	cp1Again, err := cache.getOrCompile(key, scriptName, scriptContents, nil, plainPredeclared, true)
	if err != nil || cp1Again != cp1 {
		t.Fatalf("plain second lookup = (%p, %v), want %p", cp1Again, err, cp1)
	}
	cp2Again, err := cache.getOrCompile(key, scriptName, scriptContents, nil, shadowedPredeclared, true)
	if err != nil || cp2Again != cp2 {
		t.Fatalf("shadowed second lookup = (%p, %v), want %p", cp2Again, err, cp2)
	}
	if got := compiles.Load(); got != 2 {
		t.Fatalf("compile count = %d, want 2", got)
	}
}

func TestProgramCache_ConcurrentVersionsDoNotThrash(t *testing.T) {
	cache := newProgramCache(defaultProgramCacheMaxVariants, defaultProgramCacheMaxBytes)
	var compiles atomic.Int32
	cache.compileFn = func(name, contents string, parsed *syntax.File, predeclared starlark.StringDict) (*compiledProgram, error) {
		compiles.Add(1)
		return compileProgram(name, contents, parsed, predeclared)
	}

	const scriptName = "workflow.star"
	v1 := "VERSION = 1\n"
	v2 := "VERSION = 2\n"
	k1 := programCacheKeyFor(scriptName, v1)
	k2 := programCacheKeyFor(scriptName, v2)
	predeclared := starlark.StringDict{}

	var wg sync.WaitGroup
	errs := make(chan error, 64)
	for i := range 32 {
		wg.Add(2)
		go func() {
			defer wg.Done()
			cp, err := cache.getOrCompile(k1, scriptName, v1, nil, predeclared, true)
			if err != nil {
				errs <- err
				return
			}
			g, err := cp.program.Init(&starlark.Thread{Name: "v1"}, predeclared)
			if err != nil || g["VERSION"].String() != "1" {
				errs <- fmt.Errorf("v1 got (%v, %v)", g["VERSION"], err)
			}
		}()
		go func(idx int) {
			defer wg.Done()
			cp, err := cache.getOrCompile(k2, scriptName, v2, nil, predeclared, true)
			if err != nil {
				errs <- err
				return
			}
			g, err := cp.program.Init(&starlark.Thread{Name: "v2"}, predeclared)
			if err != nil || g["VERSION"].String() != "2" {
				errs <- fmt.Errorf("v2[%d] got (%v, %v)", idx, g["VERSION"], err)
			}
		}(i)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}

	if got := compiles.Load(); got != 2 {
		t.Fatalf("compile count across interleaved versions = %d, want 2", got)
	}
}

func TestProgramCache_WeakRetentionAndGC(t *testing.T) {
	cache := newProgramCache(1, defaultProgramCacheMaxBytes)
	var compiles atomic.Int32
	cache.compileFn = func(name, contents string, parsed *syntax.File, predeclared starlark.StringDict) (*compiledProgram, error) {
		compiles.Add(1)
		return compileProgram(name, contents, parsed, predeclared)
	}

	rt := NewRuntimeWithModules(slogt.New(t), NewModules())
	rt.programCache = cache

	dep := &Script{
		Name:     "dep.star",
		Contents: "CONST_VAL = 42\n",
	}
	root := &Script{
		Name: "root.star",
		Contents: `
load("dep.star", "CONST_VAL")
ANSWER = CONST_VAL
`,
	}

	// Load root + dep into session1.
	session1, err := rt.LoadScript(root, WithDependencyScripts(map[string]*Script{"dep.star": dep}))
	if err != nil {
		t.Fatalf("LoadScript(root) failed: %v", err)
	}
	rootWP := weak.Make(session1.program)
	depWP := weak.Make(session1.depScriptLoader.cache["dep.star"].program)
	if rootWP.Value() == nil || depWP.Value() == nil {
		t.Fatal("expected session and dependencyScriptLoader to retain compiled programs")
	}

	// Evict both root and dep from the 1-variant strong LRU with another script.
	evictor := &Script{Name: "evict.star", Contents: "E = 1\n"}
	if _, evictErr := rt.LoadScript(evictor); evictErr != nil {
		t.Fatalf("LoadScript(evictor) failed: %v", evictErr)
	}
	for range 5 {
		runtime.GC()
	}

	// Because session1 is still alive, both root and dep stay reachable in the weak index.
	session2, err := rt.LoadScript(root, WithDependencyScripts(map[string]*Script{"dep.star": dep}))
	if err != nil {
		t.Fatalf("second LoadScript(root) failed: %v", err)
	}
	if session2.program != session1.program {
		t.Fatal("root program was not reused from weak index while session1 remained alive")
	}
	if session2.depScriptLoader.cache["dep.star"].program != session1.depScriptLoader.cache["dep.star"].program {
		t.Fatal("dependency program was not reused from weak index while session1 remained alive")
	}
	if got := compiles.Load(); got != 3 {
		t.Fatalf("compile count = %d, want 3 (root, dep, evictor)", got)
	}

	// Drop all sessions and evict from strong LRU so both root and dep become GC-eligible.
	runtime.KeepAlive(session1)
	runtime.KeepAlive(session2)
	session1 = nil
	session2 = nil
	if _, evictErr := rt.LoadScript(&Script{Name: "evict2.star", Contents: "E2 = 2\n"}); evictErr != nil {
		t.Fatalf("LoadScript(evict2) failed: %v", evictErr)
	}

	collected := false
	for range 500 {
		runtime.GC()
		runtime.Gosched()
		if rootWP.Value() == nil && depWP.Value() == nil && !hasWeakEntry(cache, root.Name, root.Contents) && !hasWeakEntry(cache, dep.Name, dep.Contents) {
			collected = true
			break
		}
	}
	if !collected {
		t.Fatalf("evicted programs were not collected and cleaned from weak index (rootLive=%v depLive=%v rootInMap=%v depInMap=%v)",
			rootWP.Value() != nil, depWP.Value() != nil,
			hasWeakEntry(cache, root.Name, root.Contents), hasWeakEntry(cache, dep.Name, dep.Contents))
	}
}

func TestProgramCache_SingleflightColdCompile(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cache := newProgramCache(defaultProgramCacheMaxVariants, defaultProgramCacheMaxBytes)
		var compiles atomic.Int32
		started := make(chan struct{})
		release := make(chan struct{})

		cache.compileFn = func(name, contents string, parsed *syntax.File, predeclared starlark.StringDict) (*compiledProgram, error) {
			compiles.Add(1)
			close(started)
			<-release
			return compileProgram(name, contents, parsed, predeclared)
		}

		const workers = 16
		const scriptName = "cold.star"
		const scriptContents = "X = 7\n"
		key := programCacheKeyFor(scriptName, scriptContents)
		predeclared := starlark.StringDict{}

		results := make([]*compiledProgram, workers)
		errs := make([]error, workers)
		var wg sync.WaitGroup

		// Launch leader as non-pinning (validation) and followers as pinning to verify
		// singleflight coalescing AND that a pinning follower promotes the shared result.
		wg.Add(1)
		go func() {
			defer wg.Done()
			results[0], errs[0] = cache.getOrCompile(key, scriptName, scriptContents, nil, predeclared, false)
		}()
		<-started

		for i := 1; i < workers; i++ {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				results[idx], errs[idx] = cache.getOrCompile(key, scriptName, scriptContents, nil, predeclared, true)
			}(i)
		}
		// Wait until every follower is durably blocked inside singleflight before releasing leader.
		synctest.Wait()
		close(release)
		wg.Wait()

		if got := compiles.Load(); got != 1 {
			t.Fatalf("cold compile count = %d, want 1", got)
		}
		for i := range workers {
			if errs[i] != nil {
				t.Fatalf("worker %d error: %v", i, errs[i])
			}
			if results[i] == nil || results[i] != results[0] {
				t.Fatalf("worker %d got %p, want shared %p", i, results[i], results[0])
			}
		}
		if !isPinnedInLRU(cache, results[0]) {
			t.Fatal("expected pinning follower to promote shared program into strong LRU")
		}
	})
}

func TestProgramCache_SingleflightFallbackOnResolveErrorAndMismatch(t *testing.T) {
	t.Run("resolve_error_isolates_valid_caller_and_no_convoy", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			cache := newProgramCache(defaultProgramCacheMaxVariants, defaultProgramCacheMaxBytes)
			const failingWaiters = 4
			leaderStarted := make(chan struct{})
			leaderRelease := make(chan struct{})
			fallbackArrived := make(chan struct{}, failingWaiters)
			fallbackRelease := make(chan struct{})
			var calls atomic.Int32

			cache.compileFn = func(name, contents string, parsed *syntax.File, predeclared starlark.StringDict) (*compiledProgram, error) {
				if calls.Add(1) == 1 {
					close(leaderStarted)
					<-leaderRelease
					return compileProgram(name, contents, parsed, predeclared)
				}
				if !predeclared.Has("custom_mod") {
					// If fallback waiters serialized through singleflight instead of running
					// concurrently, only one could reach this barrier and synctest would deadlock.
					fallbackArrived <- struct{}{}
					<-fallbackRelease
				}
				return compileProgram(name, contents, parsed, predeclared)
			}

			const scriptName = "needs_mod.star"
			const scriptContents = "X = custom_mod\n"
			key := programCacheKeyFor(scriptName, scriptContents)

			var wg sync.WaitGroup
			var errLeader error
			wg.Add(1)
			go func() {
				defer wg.Done()
				_, errLeader = cache.getOrCompile(key, scriptName, scriptContents, nil, starlark.StringDict{}, true)
			}()
			<-leaderStarted

			waiterErrs := make([]error, failingWaiters)
			for i := range failingWaiters {
				wg.Add(1)
				go func(idx int) {
					defer wg.Done()
					_, waiterErrs[idx] = cache.getOrCompile(key, scriptName, scriptContents, nil, starlark.StringDict{}, true)
				}(i)
			}

			var cpGood *compiledProgram
			var errGood error
			wg.Add(1)
			go func() {
				defer wg.Done()
				cpGood, errGood = cache.getOrCompile(key, scriptName, scriptContents, nil, starlark.StringDict{"custom_mod": starlark.MakeInt(1)}, true)
			}()

			synctest.Wait()
			close(leaderRelease)

			for range failingWaiters {
				<-fallbackArrived
			}
			close(fallbackRelease)
			wg.Wait()

			if errLeader == nil {
				t.Fatal("expected resolve error for leader without custom_mod")
			}
			for i, err := range waiterErrs {
				if err == nil {
					t.Fatalf("expected resolve error for failing waiter %d", i)
				}
			}
			if errGood != nil || cpGood == nil {
				t.Fatalf("valid caller failed due to peer resolve error: (%p, %v)", cpGood, errGood)
			}
		})
	})

	t.Run("variant_mismatch_falls_back_directly", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			cache := newProgramCache(defaultProgramCacheMaxVariants, defaultProgramCacheMaxBytes)
			leaderStarted := make(chan struct{})
			leaderRelease := make(chan struct{})
			var compiles atomic.Int32

			cache.compileFn = func(name, contents string, parsed *syntax.File, predeclared starlark.StringDict) (*compiledProgram, error) {
				if compiles.Add(1) == 1 {
					close(leaderStarted)
					<-leaderRelease
				}
				return compileProgram(name, contents, parsed, predeclared)
			}

			const scriptName = "mismatch.star"
			const scriptContents = "N = len([1, 2])\n"
			key := programCacheKeyFor(scriptName, scriptContents)

			customLen := starlark.NewBuiltin("len", func(*starlark.Thread, *starlark.Builtin, starlark.Tuple, []starlark.Tuple) (starlark.Value, error) {
				return starlark.MakeInt(42), nil
			})

			var cpPlain, cpShadow *compiledProgram
			var errPlain, errShadow error
			var wg sync.WaitGroup

			wg.Add(1)
			go func() {
				defer wg.Done()
				cpPlain, errPlain = cache.getOrCompile(key, scriptName, scriptContents, nil, starlark.StringDict{}, true)
			}()
			<-leaderStarted

			wg.Add(1)
			go func() {
				defer wg.Done()
				cpShadow, errShadow = cache.getOrCompile(key, scriptName, scriptContents, nil, starlark.StringDict{"len": customLen}, true)
			}()

			synctest.Wait()
			close(leaderRelease)
			wg.Wait()

			if errPlain != nil || errShadow != nil {
				t.Fatalf("unexpected errors: plain=%v shadow=%v", errPlain, errShadow)
			}
			if cpPlain == nil || cpShadow == nil || cpPlain == cpShadow {
				t.Fatalf("expected distinct variants, got plain=%p shadow=%p", cpPlain, cpShadow)
			}
			if got := compiles.Load(); got != 2 {
				t.Fatalf("compile count = %d, want 2", got)
			}
		})
	})

	t.Run("syntax_error_shared_without_reparse", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			cache := newProgramCache(defaultProgramCacheMaxVariants, defaultProgramCacheMaxBytes)
			leaderStarted := make(chan struct{})
			leaderRelease := make(chan struct{})
			var compiles atomic.Int32

			cache.compileFn = func(name, contents string, parsed *syntax.File, predeclared starlark.StringDict) (*compiledProgram, error) {
				if compiles.Add(1) == 1 {
					close(leaderStarted)
					<-leaderRelease
				}
				return compileProgram(name, contents, parsed, predeclared)
			}

			const scriptName = "bad_dep.star"
			const scriptContents = "def broken(): = 1\n"
			key := programCacheKeyFor(scriptName, scriptContents)

			var err1, err2 error
			var wg sync.WaitGroup

			wg.Add(1)
			go func() {
				defer wg.Done()
				_, err1 = cache.getOrCompile(key, scriptName, scriptContents, nil, starlark.StringDict{}, true)
			}()
			<-leaderStarted

			wg.Add(1)
			go func() {
				defer wg.Done()
				_, err2 = cache.getOrCompile(key, scriptName, scriptContents, nil, starlark.StringDict{"a": starlark.MakeInt(1)}, true)
			}()

			synctest.Wait()
			close(leaderRelease)
			wg.Wait()

			var sErr1, sErr2 syntax.Error
			if !errors.As(err1, &sErr1) || !errors.As(err2, &sErr2) {
				t.Fatalf("expected syntax.Error for both callers, got err1=%v err2=%v", err1, err2)
			}
			if got := compiles.Load(); got != 1 {
				t.Fatalf("compile count = %d, want 1", got)
			}
		})
	})
}

func TestProgramCache_LRUBoundsAndValidationWeakOnly(t *testing.T) {
	t.Run("variant_cap_evicts_across_same_key_variants", func(t *testing.T) {
		cache := newProgramCache(2, defaultProgramCacheMaxBytes)
		const scriptName = "variants.star"
		const scriptContents = "X = len([1]) + int(1)\n"
		key := programCacheKeyFor(scriptName, scriptContents)

		customLen := starlark.NewBuiltin("len", func(*starlark.Thread, *starlark.Builtin, starlark.Tuple, []starlark.Tuple) (starlark.Value, error) {
			return starlark.MakeInt(1), nil
		})
		customInt := starlark.NewBuiltin("int", func(*starlark.Thread, *starlark.Builtin, starlark.Tuple, []starlark.Tuple) (starlark.Value, error) {
			return starlark.MakeInt(2), nil
		})

		cp1, err := cache.getOrCompile(key, scriptName, scriptContents, nil, starlark.StringDict{}, true)
		if err != nil {
			t.Fatalf("cp1 failed: %v", err)
		}
		cp2, err := cache.getOrCompile(key, scriptName, scriptContents, nil, starlark.StringDict{"len": customLen}, true)
		if err != nil {
			t.Fatalf("cp2 failed: %v", err)
		}
		cp3, err := cache.getOrCompile(key, scriptName, scriptContents, nil, starlark.StringDict{"int": customInt}, true)
		if err != nil {
			t.Fatalf("cp3 failed: %v", err)
		}

		count, _ := lruStats(cache)
		if count != 2 {
			t.Fatalf("lru count = %d, want 2", count)
		}
		if isPinnedInLRU(cache, cp1) {
			t.Fatal("expected oldest same-key variant cp1 to be evicted from strong LRU")
		}
		if !isPinnedInLRU(cache, cp2) || !isPinnedInLRU(cache, cp3) {
			t.Fatal("expected cp2 and cp3 to remain pinned in strong LRU")
		}
	})

	t.Run("byte_budget_and_oversized_weak_only", func(t *testing.T) {
		cache := newProgramCache(10, 64)

		s1Name, s1Code := "a.star", "A = '"+strings.Repeat("a", 30)+"'\n" // ~42 bytes
		s2Name, s2Code := "b.star", "B = '"+strings.Repeat("b", 30)+"'\n" // ~42 bytes
		bigName, bigCode := "big.star", "BIG = '"+strings.Repeat("z", 80)+"'\n"

		cp1, err := cache.getOrCompile(programCacheKeyFor(s1Name, s1Code), s1Name, s1Code, nil, starlark.StringDict{}, true)
		if err != nil {
			t.Fatalf("cp1 failed: %v", err)
		}
		cp2, err := cache.getOrCompile(programCacheKeyFor(s2Name, s2Code), s2Name, s2Code, nil, starlark.StringDict{}, true)
		if err != nil {
			t.Fatalf("cp2 failed: %v", err)
		}
		if isPinnedInLRU(cache, cp1) || !isPinnedInLRU(cache, cp2) {
			t.Fatal("expected byte budget to evict cp1 and keep cp2")
		}
		count, bytes := lruStats(cache)
		if count != 1 || bytes > 64 {
			t.Fatalf("lruStats = (%d, %d), want count=1 and bytes<=64", count, bytes)
		}

		// Oversized script (> maxBytes) stays weak-only without evicting cp2.
		cpBig, err := cache.getOrCompile(programCacheKeyFor(bigName, bigCode), bigName, bigCode, nil, starlark.StringDict{}, true)
		if err != nil {
			t.Fatalf("cpBig failed: %v", err)
		}
		if isPinnedInLRU(cache, cpBig) {
			t.Fatal("expected oversized script to stay weak-only")
		}
		if !isPinnedInLRU(cache, cp2) {
			t.Fatal("oversized script must not evict pinned cp2")
		}
		cpBigAgain, err := cache.getOrCompile(programCacheKeyFor(bigName, bigCode), bigName, bigCode, nil, starlark.StringDict{}, true)
		if err != nil || cpBigAgain != cpBig {
			t.Fatalf("expected weak hit while cpBig is alive, got (%p, %v) want %p", cpBigAgain, err, cpBig)
		}
		runtime.KeepAlive(cpBig)
	})

	t.Run("validation_sessions_do_not_pin_or_evict", func(t *testing.T) {
		cache := newProgramCache(1, defaultProgramCacheMaxBytes)
		rt := NewRuntimeWithModules(slogt.New(t), NewModules())
		rt.programCache = cache

		prod, err := rt.LoadScript(&Script{Name: "prod.star", Contents: "PROD = 1\n"})
		if err != nil {
			t.Fatalf("LoadScript(prod) failed: %v", err)
		}
		if !isPinnedInLRU(cache, prod.program) {
			t.Fatal("expected prod script to be pinned in strong LRU")
		}

		valSession, err := rt.LoadScript(&Script{Name: "upload.star", Contents: "U = 1\n"}, WithValidationSession())
		if err != nil {
			t.Fatalf("validation LoadScript failed: %v", err)
		}
		metaSession, err := rt.LoadScript(&Script{Name: "meta.star", Contents: "M = 1\n"}, WithMetadataValidationSession())
		if err != nil {
			t.Fatalf("metadata validation LoadScript failed: %v", err)
		}
		if _, err = rt.LoadScript(&Script{Name: "rejected.star", Contents: `fail("bad")`}, WithValidationSession()); err == nil {
			t.Fatal("expected rejected validation script to fail")
		}

		if !isPinnedInLRU(cache, prod.program) {
			t.Fatal("validation sessions must not evict prod script from strong LRU")
		}
		if isPinnedInLRU(cache, valSession.program) || isPinnedInLRU(cache, metaSession.program) {
			t.Fatal("validation sessions must not pin entries in strong LRU")
		}

		// Live validation session still reuses weak-cached program.
		valSession2, err := rt.LoadScript(&Script{Name: "upload.star", Contents: "U = 1\n"}, WithValidationSession())
		if err != nil {
			t.Fatalf("second validation LoadScript failed: %v", err)
		}
		if valSession2.program != valSession.program {
			t.Fatal("expected second validation session to hit weak cache while first session is alive")
		}
		runtime.KeepAlive(valSession)
		runtime.KeepAlive(metaSession)
	})
}

func TestProgramCache_RootParsePrecedenceAndDependencySyntax(t *testing.T) {
	syntaxBad := &Script{
		Name:     "bad_syntax.star",
		Contents: "x = 1\ndef broken(): = 2\n",
	}

	t.Run("nil_logger_returns_parse_error", func(t *testing.T) {
		rt := NewRuntime(nil)
		_, err := rt.LoadScript(syntaxBad)
		if err == nil {
			t.Fatal("expected parse error, got nil")
		}
		wantPrefix := `error loading script: error parsing script on line 2 : "def broken(): = 2",`
		if !strings.HasPrefix(err.Error(), wantPrefix) {
			t.Fatalf("err = %q, want prefix %q", err.Error(), wantPrefix)
		}
		var pErr syntax.Error
		if !errors.As(err, &pErr) {
			t.Fatalf("expected syntax.Error in unwrap chain, got %T: %v", err, err)
		}
	})

	t.Run("failing_builtin_does_not_mask_root_syntax_error", func(t *testing.T) {
		builtinCalled := false
		rt := NewRuntimeWithModules(slogt.New(t), NewModules(
			WithModule("broken_mod", ModuleFunc("fails when constructed", func(*Session, *slog.Logger) StarDict {
				builtinCalled = true
				// Non-convertible channel causes constructBuiltIns to return an error.
				return StarDict{"bad": MakeStarValue("bad", make(chan int))}
			})),
		))

		_, err := rt.LoadScript(syntaxBad)
		if err == nil || !strings.HasPrefix(err.Error(), "error loading script: error parsing script on line 2") {
			t.Fatalf("expected root parse error before builtin construction, got %v", err)
		}
		if builtinCalled {
			t.Fatal("constructBuiltIns must not run when root script has a syntax error")
		}
	})

	t.Run("workflow_context_root_syntax_error_skips_cleanup", func(t *testing.T) {
		for _, cancelBeforeLoad := range []bool{false, true} {
			name := "normal"
			if cancelBeforeLoad {
				name = "canceled"
			}
			t.Run(name, func(t *testing.T) {
				cleanupCalled := 0
				rt := NewRuntimeWithModules(slogt.New(t), NewModules(
					WithModule("cleaner", sessionCleanerModuleFunc(func(ctx workflow.Context) error {
						cleanupCalled++
						return nil
					})),
				))

				testSuite := &testsuite.WorkflowTestSuite{}
				env := testSuite.NewTestWorkflowEnvironment()
				testWf := func(ctx workflow.Context) error {
					if cancelBeforeLoad {
						var cancel workflow.CancelFunc
						ctx, cancel = workflow.WithCancel(ctx)
						cancel()
					}
					_, err := rt.LoadScript(syntaxBad, WithWorkflowContext(ctx))
					if err == nil || !strings.HasPrefix(err.Error(), "error loading script: error parsing script on line 2") {
						return fmt.Errorf("unexpected error: %v", err)
					}
					return nil
				}
				env.RegisterWorkflow(testWf)
				env.ExecuteWorkflow(testWf)
				if err := env.GetWorkflowError(); err != nil {
					t.Fatalf("workflow failed: %v", err)
				}
				if cleanupCalled != 0 {
					t.Fatalf("cleanupCalled = %d, want 0 for root syntax error", cleanupCalled)
				}
			})
		}
	})

	t.Run("dependency_syntax_error_preserves_exec_wrapping", func(t *testing.T) {
		rt := NewRuntimeWithModules(slogt.New(t), NewModules())
		_, err := rt.LoadScript(
			&Script{Name: "loader.star", Contents: `load("bad_syntax_dep.star", "X")`},
			WithScriptSource(func(context.Context, string) (*Script, error) {
				return &Script{Name: "bad_syntax_dep.star", Contents: "def broken(): = 2\n"}, nil
			}),
		)
		if err == nil {
			t.Fatal("expected dependency syntax error, got nil")
		}
		if !strings.HasPrefix(err.Error(), "error executing script: couldn't exec file:") {
			t.Fatalf("dep syntax error = %q, want exec wrapping", err.Error())
		}
		var pErr syntax.Error
		if !errors.As(err, &pErr) {
			t.Fatalf("expected syntax.Error in unwrap chain, got %T: %v", err, err)
		}
	})
}

func TestProgramCache_ErrorFormattingPreserved(t *testing.T) {
	rt := NewRuntimeWithModules(slogt.New(t), NewModules())
	cache := newProgramCache(defaultProgramCacheMaxVariants, defaultProgramCacheMaxBytes)
	var compiles atomic.Int32
	cache.compileFn = func(name, contents string, parsed *syntax.File, predeclared starlark.StringDict) (*compiledProgram, error) {
		compiles.Add(1)
		return compileProgram(name, contents, parsed, predeclared)
	}
	rt.programCache = cache

	// 1. Syntax error in LoadScript preserves exact line formatting and syntax.Error unwrap.
	syntaxScript := &Script{
		Name:     "bad_syntax.star",
		Contents: "x = 1\ndef broken(): = 2\n",
	}
	_, err := rt.LoadScript(syntaxScript)
	if err == nil {
		t.Fatal("expected syntax error, got nil")
	}
	wantPrefix := `error loading script: error parsing script on line 2 : "def broken(): = 2",`
	if !strings.HasPrefix(err.Error(), wantPrefix) {
		t.Fatalf("syntax error = %q, want prefix %q", err.Error(), wantPrefix)
	}
	var pErr syntax.Error
	if !errors.As(err, &pErr) {
		t.Fatalf("expected syntax.Error in unwrap chain, got %T: %v", err, err)
	}

	// 2. Runtime eval error preserves "error executing script: couldn't exec file: ...".
	failScript := &Script{
		Name:     "fail.star",
		Contents: `fail("this is a test")`,
	}
	_, err = rt.LoadScript(failScript)
	if err == nil {
		t.Fatal("expected eval error, got nil")
	}
	if got, want := err.Error(), `error executing script: couldn't exec file: fail: this is a test`; got != want {
		t.Fatalf("eval error = %q, want %q", got, want)
	}

	// 3. Valid script skips redundant parse/compile on cache hit.
	validScript := &Script{
		Name:     "ok.star",
		Contents: "OK = True\n",
	}
	if _, loadErr := rt.LoadScript(validScript); loadErr != nil {
		t.Fatalf("first valid LoadScript failed: %v", loadErr)
	}
	beforeSecond := compiles.Load()
	if _, loadErr := rt.LoadScript(validScript); loadErr != nil {
		t.Fatalf("second valid LoadScript failed: %v", loadErr)
	}
	if got := compiles.Load(); got != beforeSecond {
		t.Fatalf("cache hit recompiled script: compiles went %d -> %d", beforeSecond, got)
	}

	// 4. Resolve error in dependency via load() keeps couldn't exec file formatting.
	_, err = rt.LoadScript(
		&Script{Name: "loader.star", Contents: `load("bad_dep.star", "X")`},
		WithScriptSource(func(context.Context, string) (*Script, error) {
			return &Script{Name: "bad_dep.star", Contents: "X = missing_symbol\n"}, nil
		}),
	)
	if err == nil || !strings.Contains(err.Error(), "error executing script: couldn't exec file:") {
		t.Fatalf("dep resolve error = %v, want wrapped exec error", err)
	}
}

func TestProgramCache_ConcurrentLoadScriptDistinctSessionValues(t *testing.T) {
	cache := newProgramCache(defaultProgramCacheMaxVariants, defaultProgramCacheMaxBytes)
	var compiles atomic.Int32
	cache.compileFn = func(name, contents string, parsed *syntax.File, predeclared starlark.StringDict) (*compiledProgram, error) {
		compiles.Add(1)
		return compileProgram(name, contents, parsed, predeclared)
	}

	var nextID atomic.Int64
	rt := NewRuntimeWithModules(slogt.New(t), NewModules(
		WithModule("mod", ModuleFunc("test module", func(*Session, *slog.Logger) StarDict {
			id := int(nextID.Add(1))
			return StarDict{"v": MakeStarValue("v", id)}
		})),
	))
	rt.programCache = cache
	script := &Script{Name: "concurrent.star", Contents: "X = mod.v\n"}

	// Warm the cache once so concurrent sessions exercise shared bytecode.
	warmSession, err := rt.LoadScript(script)
	if err != nil {
		t.Fatalf("warm LoadScript failed: %v", err)
	}
	if got := compiles.Load(); got != 1 {
		t.Fatalf("warm compile count = %d, want 1", got)
	}

	const workers = 16
	seen := make([]string, workers)
	errs := make([]error, workers)
	var wg sync.WaitGroup
	for i := range workers {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			s, loadErr := rt.LoadScript(script)
			if loadErr != nil {
				errs[idx] = loadErr
				return
			}
			if s.program != warmSession.program {
				errs[idx] = fmt.Errorf("worker %d did not reuse shared program", idx)
				return
			}
			val, getErr := s.GetGlobal("X")
			if getErr != nil {
				errs[idx] = getErr
				return
			}
			if val == nil {
				errs[idx] = errors.New("global X was nil")
				return
			}
			seen[idx] = val.String()
		}(i)
	}
	wg.Wait()

	unique := make(map[string]struct{}, workers)
	for i := range workers {
		if errs[i] != nil {
			t.Fatalf("worker %d failed: %v", i, errs[i])
		}
		if _, parseErr := strconv.Atoi(seen[i]); parseErr != nil {
			t.Fatalf("worker %d unexpected X = %q: %v", i, seen[i], parseErr)
		}
		unique[seen[i]] = struct{}{}
	}
	if len(unique) != workers {
		t.Fatalf("observed %d unique session values across %d concurrent warm sessions, want %d (values: %v)",
			len(unique), workers, workers, seen)
	}
	if got := compiles.Load(); got != 1 {
		t.Fatalf("compile count after concurrent warm sessions = %d, want 1", got)
	}
}
