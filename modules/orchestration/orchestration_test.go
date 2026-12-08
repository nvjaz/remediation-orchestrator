// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package orchestration

import (
	"context"
	"fmt"
	"log/slog"
	"strings"
	"testing"

	"github.com/google/uuid"
	"github.com/neilotoole/slogt"
	"go.temporal.io/sdk/client"
	"go.temporal.io/sdk/testsuite"
	"go.temporal.io/sdk/workflow"

	"github.com/dsx-ai-factory/remediation-orchestrator/modules/workflows"
	"github.com/dsx-ai-factory/remediation-orchestrator/sdk/core"
	"github.com/dsx-ai-factory/remediation-orchestrator/sdk/knowledge"
	knowledgestar "github.com/dsx-ai-factory/remediation-orchestrator/sdk/knowledge/starlark"
	"github.com/dsx-ai-factory/remediation-orchestrator/sdk/scriptrt"
	"github.com/dsx-ai-factory/remediation-orchestrator/sdk/store/mockstore"
	"github.com/dsx-ai-factory/remediation-orchestrator/sdk/worker/workertest"
	"github.com/dsx-ai-factory/remediation-orchestrator/third_party/starlark-go/starlark"
)

const factWorkflowScript = `
def handle_fact():
    pass

wf = register_workflow(handle_fact)
`

type testModule struct {
	*Controller
}

var (
	_ Module          = (*testModule)(nil)
	_ LaunchLifecycle = (*testModule)(nil)
)

func (*testModule) PrepareFactLaunch(context.Context, *scriptrt.Entrypoint, Trigger, *knowledge.Fact, string) (*PreparedLaunch, error) {
	return nil, fmt.Errorf("registration must not prepare a workflow launch")
}

func (*testModule) FactLaunchSucceeded(context.Context, *PreparedLaunch, client.WorkflowRun) error {
	return nil
}

func (*testModule) FactLaunchFailed(context.Context, *PreparedLaunch, error) error {
	return nil
}

func factRuntime(t *testing.T, extra ...scriptrt.ModuleOptions) *scriptrt.Runtime {
	t.Helper()
	options := []scriptrt.ModuleOptions{scriptrt.WithBuiltin(workflows.NewModule(nil))}
	for _, name := range []string{"breakfix", "screentest"} {
		module := &testModule{}
		controller, err := NewController(name, module, workertest.NewRecordingWorker(), ControllerConfig{})
		if err != nil {
			t.Fatal(err)
		}
		module.Controller = controller
		options = append(options, scriptrt.WithModule(name, module))
	}
	for _, provider := range []struct{ source, fact string }{
		{"slurm", "node_state"},
		{"inventory", "rack_ready"},
	} {
		catalog, err := knowledgestar.NewFactCatalog(map[string]*knowledge.Fact{
			provider.fact: {
				System:     provider.source,
				Properties: []knowledge.Property{{Type: "fact_type", Value: provider.fact}},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		options = append(options, scriptrt.WithModule(provider.source, scriptrt.ModuleFunc(
			"Test provider facts.",
			func(*scriptrt.Session, *slog.Logger) scriptrt.StarDict {
				return scriptrt.StarDict{
					"facts": scriptrt.MakeStarValue("Published fact selectors.", catalog),
				}
			},
		)))
	}
	options = append(options, extra...)
	return scriptrt.NewRuntimeWithModules(slogt.New(t), scriptrt.NewModules(options...))
}

func TestOnFactRegistration(t *testing.T) {
	for _, tc := range []struct{ module, source, fact string }{
		{"breakfix", "slurm", "node_state"},
		{"screentest", "inventory", "rack_ready"},
	} {
		t.Run(tc.module, func(t *testing.T) {
			script := scriptrt.Script{
				ID: uuid.New(), Name: "facts.star",
				Contents: factWorkflowScript + fmt.Sprintf(`
properties = {"state": "ready", "consumer_specific": "yes"}
%s.on_fact("ready_callback", wf, source=%q, fact=%s.facts.%s,
    match=properties)
properties["state"] = "changed"
`, tc.module, tc.source, tc.source, tc.fact),
			}
			for _, validation := range []bool{false, true} {
				var options []scriptrt.SessionOption
				if validation {
					options = append(options, scriptrt.WithMetadataValidationSession())
				}
				session, err := factRuntime(t).LoadScript(&script, options...)
				if err != nil {
					t.Fatal(err)
				}
				entrypoint, err := session.GetEntrypoint(scriptrt.EntrypointTypeOnFact, "ready_callback")
				if err != nil {
					t.Fatal(err)
				}
				if entrypoint.ScriptID() != script.ID || entrypoint.ScriptName() != script.Name || entrypoint.WorkflowName() != "handle_fact" {
					t.Fatalf("entrypoint identity does not match script and workflow: %v", entrypoint)
				}
				trigger, err := scriptrt.GetEntrypointOpt[Trigger](entrypoint, "opts")
				if err != nil {
					t.Fatal(err)
				}
				if trigger.Source != tc.source || trigger.Fact == nil || trigger.FactName != tc.fact || trigger.Fact.System != tc.source || len(trigger.Fact.Properties) != 1 || trigger.Fact.Properties[0] != (knowledge.Property{Type: "fact_type", Value: tc.fact}) || trigger.Match["state"] != "ready" || trigger.Match["consumer_specific"] != "yes" {
					t.Fatalf("unexpected registration: %+v", trigger)
				}
				if !validation {
					store := mockstore.NewMockStore(mockstore.MockStoreData{Scripts: []scriptrt.Script{script}})
					if err := core.PersistEntrypoints(t.Context(), store, session); err != nil {
						t.Fatal(err)
					}
					entries, err := store.GetLatestEntrypoints(t.Context(), scriptrt.EntrypointTypeOnFact)
					if err != nil || len(entries) != 1 || entries[0].Name() != "ready_callback" {
						t.Fatalf("persisted entrypoints = %v, error = %v", entries, err)
					}
				}
			}
		})
	}
}

func TestOnFactInvalidRegistrations(t *testing.T) {
	for _, tc := range []struct{ name, code, want string }{
		{"empty callback", `breakfix.on_fact("", wf, "slurm", slurm.facts.node_state)`, "callback_name must not be empty"},
		{"empty source", `breakfix.on_fact("cb", wf, " ", slurm.facts.node_state)`, "source must not be empty"},
		{"nil fact", `breakfix.on_fact("cb", wf, "slurm", None)`, "fact must be a Knowledge Graph selector"},
		{"string fact", `breakfix.on_fact("cb", wf, "slurm", "node_state")`, "fact must be a Knowledge Graph selector"},
		{"wrong source", `breakfix.on_fact("cb", wf, "inventory", slurm.facts.node_state)`, "belongs to source"},
		{"subject kind argument removed", `breakfix.on_fact("cb", wf, "slurm", slurm.facts.node_state, subject_kind="rack")`, "unknown kwarg"},
		{"empty property", `breakfix.on_fact("cb", wf, "slurm", slurm.facts.node_state, match={"": "x"})`, "property name must not be empty"},
		{"wrong match type", `breakfix.on_fact("cb", wf, "slurm", slurm.facts.node_state, match={"state": 1})`, "must be strings"},
		{"match is not a dictionary", `breakfix.on_fact("cb", wf, "slurm", slurm.facts.node_state, match="ready")`, "must be a dictionary"},
		{"wrong workflow type", `breakfix.on_fact("cb", handle_fact, "slurm", slurm.facts.node_state)`, "couldn't convert"},
		{"nested registration", `
def setup():
    breakfix.on_fact("cb", wf, "slurm", slurm.facts.node_state)
setup()`, "must be called at script top level"},
		{"duplicate callback", `
breakfix.on_fact("cb", wf, "slurm", slurm.facts.node_state)
breakfix.on_fact("cb", wf, "inventory", inventory.facts.rack_ready)`, "already registered"},
		{"duplicate across modules", `
breakfix.on_fact("cb", wf, "slurm", slurm.facts.node_state)
screentest.on_fact("cb", wf, "inventory", inventory.facts.rack_ready)`, "already registered"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := factRuntime(t).LoadScript(&scriptrt.Script{Name: "invalid.star", Contents: factWorkflowScript + tc.code})
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("LoadScript() error = %v, want containing %q", err, tc.want)
			}
		})
	}
}

func TestOnFactRejectsRuntimeRegistration(t *testing.T) {
	rt := factRuntime(t)
	script := &scriptrt.Script{Name: "runtime.star", Contents: factWorkflowScript + `
breakfix.on_fact("top_level", wf, "slurm", slurm.facts.node_state)

def runtime_registration():
    breakfix.on_fact("runtime", wf, "slurm", slurm.facts.node_state)
`}
	var suite testsuite.WorkflowTestSuite
	env := suite.NewTestWorkflowEnvironment()
	env.ExecuteWorkflow(func(ctx workflow.Context) error {
		session, err := rt.LoadScript(script, scriptrt.WithWorkflowContext(ctx))
		if err != nil {
			return err
		}
		fn, err := session.GetGlobal("runtime_registration")
		if err != nil {
			return err
		}
		args, err := scriptrt.NewArgsFromMap(rt, fn.(*starlark.Function), nil)
		if err != nil {
			return err
		}
		_, err = session.Execute(fn, args, scriptrt.WithTemporalThreadModifier(ctx))
		return err
	})
	err := env.GetWorkflowError()
	if err == nil || !strings.Contains(err.Error(), "cannot call on_fact from a temporal workflow") {
		t.Fatalf("workflow error = %v", err)
	}
}

func TestNewControllerRequiresTypeAndLifecycle(t *testing.T) {
	if _, err := NewController(" ", &testModule{}, workertest.NewRecordingWorker(), ControllerConfig{}); err == nil {
		t.Fatal("NewController accepted an empty orchestration type")
	}
	if _, err := NewController("breakfix", nil, workertest.NewRecordingWorker(), ControllerConfig{}); err == nil {
		t.Fatal("NewController accepted a missing lifecycle implementation")
	}
	if _, err := NewController("breakfix", &testModule{}, nil, ControllerConfig{}); err == nil {
		t.Fatal("NewController accepted a missing worker")
	}
}

func TestOnFactSourceAvailability(t *testing.T) {
	for _, loaded := range []bool{false, true} {
		var extra []scriptrt.ModuleOptions
		if loaded {
			extra = append(extra, scriptrt.WithModule("extra", scriptrt.ModuleFunc("Extra provider.", func(*scriptrt.Session, *slog.Logger) scriptrt.StarDict {
				return scriptrt.StarDict{}
			})))
		}
		session, err := factRuntime(t, extra...).LoadScript(&scriptrt.Script{Name: "source.star", Contents: factWorkflowScript})
		if err != nil {
			t.Fatal(err)
		}
		entrypoint, err := session.GetEntrypoint(scriptrt.EntrypointTypeHTTP, "handle_fact")
		if err != nil {
			t.Fatal(err)
		}
		controller, err := NewController("breakfix", &testModule{}, workertest.NewRecordingWorker(), ControllerConfig{})
		if err != nil {
			t.Fatal(err)
		}
		err = controller.OnFact(session, "extra", &workflows.Workflow{Spec: entrypoint.Workflow()}, Trigger{
			Source: "extra", FactName: "ready",
			Fact: &knowledge.Fact{System: "extra"},
		})
		if loaded && err != nil {
			t.Fatalf("loaded provider rejected: %v", err)
		}
		if !loaded && (err == nil || !strings.Contains(err.Error(), "is not loaded")) {
			t.Fatalf("missing provider error = %v", err)
		}
	}
}

func TestNewControllerRegistersHandlersWithoutRuntime(t *testing.T) {
	w := workertest.NewRecordingWorker()
	c, err := NewController("breakfix", &testModule{}, w, ControllerConfig{})
	if err != nil {
		t.Fatal(err)
	}
	if len(w.Workflows) != 1 || w.Workflows["breakfix/poll_fact_triggers"] == nil {
		t.Fatalf("registered workflows = %v", w.Workflows)
	}
	if len(w.Activities) != 1 || w.Activities["breakfix/reconcile_fact_triggers"] == nil {
		t.Fatalf("registered activities = %v", w.Activities)
	}
	if specs := c.ScheduleSpecs(w.TaskQueue()); len(specs) != 0 {
		t.Fatalf("registration-only construction declared execution schedules: %v", specs)
	}
}
