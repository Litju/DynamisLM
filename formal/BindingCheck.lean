import DynamisLM
import Lean.Data.Json

open Lean DynamisLM.ObservationBinding

private def check (input : Json) : Except String Json := do
  let rows ← (← input.getObjVal? "rows").getArr?
  let visible ← input.getObjVal? "visible"
  let refs ← input.getObjVal? "refs"
  let validRows := rows.size ≤ maxObservations && rows.all fun row =>
    row.getObj?.isOk && !((row.getObjVal? "id").isOk)
  let inventoryMatches := if validRows then
    let expected := (bind rows.toList).map fun (id, row) => row.setObjVal! "id" (toJson id)
    visible == toJson expected
  else false
  let result (status : String) (positions : Json := .null) :=
    Json.mkObj [("inventory", toJson inventoryMatches), ("parse", toJson status),
      ("selected", positions)]
  if !validRows then return result "invalid_request"
  match refs.getArr?.bind (·.toList.mapM Json.getStr?) with
  | .error _ => return result "invalid_proposal"
  | .ok refs =>
    match resolve rows.size refs with
    | .ok positions => return result "ok" (toJson (positions.map Fin.val))
    | .error .invalidRequest => return result "invalid_request"
    | .error .invalidProposal => return result "invalid_proposal"
    | .error .unresolved =>
      match parseRefs rows.size refs with
      | .ok () => return result "ok"
      | .error _ => return result "unresolved"

def main : IO Unit := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  repeat
    let line ← stdin.getLine
    if line.isEmpty then break
    match (Json.parse line >>= check) with
    | .error message => throw (IO.userError message)
    | .ok response => stdout.putStrLn response.compress
