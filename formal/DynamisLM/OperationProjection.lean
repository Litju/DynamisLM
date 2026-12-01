import DynamisLM.ObservationBinding

namespace DynamisLM.OperationProjection

open DynamisLM.ObservationBinding

inductive Analysis where
  | none | scalarAbsoluteChange | scalarRelativeChange | scalarLogChange
  | baselineReferenceWindowDeviation | reliabilityRandomErrorComparison
  | methodAgreementSummary | withinAthleteAssociation | betweenAthleteAssociation
  | repeatedMeasuresAnalysis | mixedEffectsAnalysis | crossTestAssociation
  deriving DecidableEq, Repr

inductive Operation where
  | none | absoluteChange | relativeDistance | withinAthleteSd | unitNormalization
  deriving DecidableEq, Repr

/-- Frozen V3 decision: only absolute change has an exposed operation in this domain. -/
def operationFor (analysis : Analysis) (count : Nat) : Operation :=
  if analysis == .scalarAbsoluteChange && count == 2 then .absoluteChange else .none

theorem operation_derivable (analysis : Analysis) (count : Fin 17) :
    operationFor analysis count.val = .absoluteChange ↔
      analysis = .scalarAbsoluteChange ∧ count.val = 2 := by
  simp [operationFor]

structure Action where
  analysis : Analysis
  operation : Operation
  observations : List String
  measurementClaims : List String
  relationshipClaims : List String
  deriving DecidableEq, Repr

structure MinimalAction where
  analysis : Analysis
  observations : List String
  measurementClaims : List String
  relationshipClaims : List String
  deriving DecidableEq, Repr

def project (action : Action) : MinimalAction :=
  ⟨action.analysis, action.observations, action.measurementClaims, action.relationshipClaims⟩

def expand (projection : MinimalAction) : Action :=
  ⟨projection.analysis, operationFor projection.analysis projection.observations.length,
    projection.observations, projection.measurementClaims, projection.relationshipClaims⟩

theorem canonical_roundtrip (action : Action)
    (canonical : action.operation = operationFor action.analysis action.observations.length) :
  expand (project action) = action := by
  cases action
  simp_all [expand, project]

theorem projection_expansion_roundtrip (projection : MinimalAction) :
    project (expand projection) = projection := by
  cases projection
  rfl

theorem projection_claims_preserved (action : Action) :
    (project action).measurementClaims = action.measurementClaims ∧
    (project action).relationshipClaims = action.relationshipClaims := by
  exact ⟨rfl, rfl⟩

theorem abstention_stays_empty :
    project (⟨Analysis.none, Operation.none, [], [], []⟩ : Action) =
      (⟨Analysis.none, [], [], []⟩ : MinimalAction) := by
  rfl

/-- Claims are decoded by the host. This predicate covers reference and operation coherence. -/
def Canonical (count : Nat) (action : Action) : Prop :=
  parseRefs count action.observations = .ok () ∧
  action.operation = operationFor action.analysis action.observations.length ∧
  (action.analysis = .none →
    action.observations = [] ∧ action.measurementClaims = [] ∧ action.relationshipClaims = [])

theorem admitted_roundtrip {count : Nat} {action : Action} (valid : Canonical count action) :
    expand (project action) = action :=
  canonical_roundtrip action valid.2.1

theorem projection_preserves_selection {count : Nat} (action : Action) :
    resolve count (project action).observations = resolve count action.observations := rfl

theorem operation_agrees_with_resolved_count {count : Nat} {action : Action}
    (valid : Canonical count action) {positions : List (Fin count)}
    (resolved : resolve count action.observations = .ok positions) :
    action.operation = operationFor action.analysis positions.length := by
  rw [(resolve_cardinality resolved).1]
  exact valid.2.1

theorem full_abstention_requires_empty_claims {count : Nat} {action : Action}
    (valid : Canonical count action) (abstains : action.analysis = .none) :
    action.operation = .none ∧ action.observations = [] ∧
      action.measurementClaims = [] ∧ action.relationshipClaims = [] := by
  refine ⟨?_, valid.2.2 abstains⟩
  rw [valid.2.1, abstains]
  rfl

end DynamisLM.OperationProjection
