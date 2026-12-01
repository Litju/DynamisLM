import DynamisLM
import Lean.Data.Json

open Lean DynamisLM.OperationProjection
open DynamisLM.ObservationBinding (parseRefs)

private def parseAnalysis (name : String) : Option Analysis :=
  match name with
  | "NONE" => some .none
  | "SCALAR_ABSOLUTE_CHANGE" => some .scalarAbsoluteChange
  | "SCALAR_RELATIVE_CHANGE" => some .scalarRelativeChange
  | "SCALAR_LOG_CHANGE" => some .scalarLogChange
  | "BASELINE_REFERENCE_WINDOW_DEVIATION" => some .baselineReferenceWindowDeviation
  | "RELIABILITY_RANDOM_ERROR_COMPARISON" => some .reliabilityRandomErrorComparison
  | "METHOD_AGREEMENT_SUMMARY" => some .methodAgreementSummary
  | "WITHIN_ATHLETE_ASSOCIATION" => some .withinAthleteAssociation
  | "BETWEEN_ATHLETE_ASSOCIATION" => some .betweenAthleteAssociation
  | "REPEATED_MEASURES_ANALYSIS" => some .repeatedMeasuresAnalysis
  | "MIXED_EFFECTS_ANALYSIS" => some .mixedEffectsAnalysis
  | "CROSS_TEST_ASSOCIATION" => some .crossTestAssociation
  | _ => none

private def opName : Operation → String
  | .none => "NONE"
  | .absoluteChange => "dynamislm:registered-operation:longitudinal-absolute-change-v1@1.0.0"
  | .relativeDistance => "dynamislm:registered-operation:duration-normalized-distance@1.0.0"
  | .withinAthleteSd => "dynamislm:registered-operation:longitudinal-within-athlete-sample-sd-v1@1.0.0"
  | .unitNormalization => "dynamislm:registered-operation:unit-normalization@1.0.0"

private def checkAction (count : Nat) (input : Json) : Except String Json := do
  let name ← (← input.getObjVal? "analysis_class").getStr?
  let some analysis := parseAnalysis name | throw "invalid analysis"
  let operation ← (← input.getObjVal? "operation").getStr?
  let refs ← fromJson? (← input.getObjVal? "observation_ids")
  let claims ← input.getObjVal? "target_claims"
  let measurement ← fromJson? (← claims.getObjVal? "measurement")
  let relationship ← fromJson? (← claims.getObjVal? "relationship")
  let minimal : MinimalAction := ⟨analysis, refs, measurement, relationship⟩
  let expanded := expand minimal
  if !(parseRefs count refs).isOk || operation != opName expanded.operation ||
      (analysis == .none && (!refs.isEmpty || !measurement.isEmpty || !relationship.isEmpty)) then
    return Json.mkObj [("canonical", toJson false)]
  let projected := project expanded
  return Json.mkObj [("canonical", toJson true),
    ("projection", Json.mkObj [("analysis_class", toJson name),
      ("observation_ids", toJson projected.observations),
      ("target_claims", Json.mkObj [("measurement", toJson projected.measurementClaims),
        ("relationship", toJson projected.relationshipClaims)])]),
    ("operation", toJson (opName expanded.operation))]

private def check (input : Json) : Except String Json := do
  let count ← (← input.getObjVal? "count").getNat?
  if count > 16 then throw "count outside frozen domain"
  if let .ok action := input.getObjVal? "action" then
    return ← checkAction count action
  let name ← (← input.getObjVal? "analysis").getStr?
  let some analysis := parseAnalysis name | throw "invalid analysis"
  let operation := operationFor analysis count
  return Json.mkObj [("operation", toJson (opName operation))]

def main : IO Unit := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  repeat
    let line ← stdin.getLine
    if line.isEmpty then break
    match Json.parse line >>= check with
    | .error message => throw (IO.userError message)
    | .ok response => stdout.putStrLn response.compress
