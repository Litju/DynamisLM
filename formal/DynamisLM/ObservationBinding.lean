import Std

namespace DynamisLM.ObservationBinding

def maxObservations : Nat := 16

/-- The displayed ordinal is one-based. The source position is zero-based. -/
def alias (position : Nat) : String :=
  "observation-" ++ toString (position + 1)

def inventory (count : Nat) : List String :=
  (List.range count).map alias

def bind (rows : List α) : List (String × α) :=
  (List.finRange rows.length).map fun position => (alias position.val, rows[position.val])

theorem alias_injective_in_v3 (i j : Fin maxObservations) :
    alias i.val = alias j.val → i = j := by
  have checked : ∀ x y : Fin maxObservations, alias x.val = alias y.val → x = y := by
    decide
  exact checked i j

theorem inventory_membership {count : Nat} {ref : String} :
    ref ∈ inventory count ↔ ∃ i < count, alias i = ref := by
  simp [inventory]

theorem inventory_unique {count : Nat} (bounded : count ≤ maxObservations) :
    (inventory count).Nodup := by
  rw [List.nodup_iff_eq_of_getElem_eq]
  intro i j hi hj equal
  have hi' : i < maxObservations := Nat.lt_of_lt_of_le (by simpa [inventory] using hi) bounded
  have hj' : j < maxObservations := Nat.lt_of_lt_of_le (by simpa [inventory] using hj) bounded
  exact congrArg Fin.val (alias_injective_in_v3 ⟨i, hi'⟩ ⟨j, hj'⟩ (by
    simpa [inventory] using equal))

theorem binding_length (rows : List α) : (bind rows).length = rows.length := by
  simp [bind]

theorem binding_at (rows : List α) (i : Nat) (h : i < rows.length) :
    (bind rows)[i]'(by simpa [binding_length] using h) = (alias i, rows[i]) := by
  simp [bind]

theorem binding_inventory (rows : List α) :
    (bind rows).map Prod.fst = inventory rows.length := by
  apply List.ext_getElem
  · simp [binding_length, inventory]
  · intro i hi _
    simp [binding_at rows i (by simpa [binding_length] using hi), inventory]

theorem binding_rows (rows : List α) : (bind rows).map Prod.snd = rows := by
  apply List.ext_getElem
  · simp [binding_length]
  · intro i hi _
    simp [binding_at rows i (by simpa [binding_length] using hi)]

private theorem position_injective {count : Nat} (bounded : count ≤ maxObservations)
    (i j : Fin count) (same : alias i.val = alias j.val) : i = j := by
  apply Fin.ext
  exact congrArg (Fin.val : Fin maxObservations → Nat) (alias_injective_in_v3
    ⟨i.val, Nat.lt_of_lt_of_le i.isLt bounded⟩ ⟨j.val, Nat.lt_of_lt_of_le j.isLt bounded⟩ same)

theorem reference_bijection (rows : List α) (bounded : rows.length ≤ maxObservations)
    (ref : String) :
    ref ∈ inventory rows.length ↔ ∃ i : Fin rows.length,
      alias i.val = ref ∧ ∀ j : Fin rows.length, alias j.val = ref → j = i := by
  rw [inventory_membership]
  constructor
  · rintro ⟨i, hi, eq⟩
    refine ⟨⟨i, hi⟩, eq, ?_⟩
    intro j hj
    exact position_injective bounded j ⟨i, hi⟩ (hj.trans eq.symm)
  · rintro ⟨i, eq, _⟩
    exact ⟨i.val, i.isLt, eq⟩

inductive RefError where
  | invalidRequest
  | invalidProposal
  | unresolved
  deriving DecidableEq, Repr

def proposalValid (refs : List String) : Prop :=
  refs.length ≤ maxObservations ∧ refs.Nodup ∧
    ∀ ref ∈ refs, ref ∈ inventory maxObservations

instance (refs : List String) : Decidable (proposalValid refs) := by
  unfold proposalValid
  infer_instance

/-- The host validates against all 16 aliases before checking request membership. -/
def parseRefs (count : Nat) (refs : List String) : Except RefError Unit :=
  if count > maxObservations then .error .invalidRequest
  else if ¬ proposalValid refs then .error .invalidProposal
  else if ∃ ref ∈ refs, ref ∉ inventory count then .error .unresolved
  else .ok ()

theorem parse_success_iff (count : Nat) (refs : List String) :
    parseRefs count refs = .ok () ↔
      count ≤ maxObservations ∧ proposalValid refs ∧ ∀ ref ∈ refs, ref ∈ inventory count := by
  by_cases large : count > maxObservations
  · simp [parseRefs, large, Nat.not_le_of_lt large]
  by_cases valid : proposalValid refs
  · simp [parseRefs, large, Nat.le_of_not_gt large, valid]
  · simp [parseRefs, large, valid]

def selected (count : Nat) (refs : List String) : List (Fin count) :=
  (List.finRange count).filter fun position => refs.contains (alias position.val)

def resolve (count : Nat) (refs : List String) : Except RefError (List (Fin count)) :=
  match parseRefs count refs with
  | .error err => .error err
  | .ok () => if refs.isEmpty then .error .unresolved else .ok (selected count refs)

theorem resolve_success_iff (count : Nat) (refs : List String) (out : List (Fin count)) :
    resolve count refs = .ok out ↔
      (count ≤ maxObservations ∧ proposalValid refs ∧ ∀ ref ∈ refs, ref ∈ inventory count) ∧
      refs ≠ [] ∧ selected count refs = out := by
  rw [← parse_success_iff]
  unfold resolve
  cases parseRefs count refs with
  | error err => simp
  | ok parsed =>
    cases parsed
    by_cases empty : refs = [] <;> simp [empty]

theorem resolve_selected_iff {count : Nat} {refs : List String} {out : List (Fin count)}
    (success : resolve count refs = .ok out) (i : Fin count) :
    i ∈ out ↔ alias i.val ∈ refs := by
  rw [← ((resolve_success_iff count refs out).mp success).2.2]
  simp [selected, List.mem_finRange]

theorem resolve_source_order {count : Nat} {refs : List String} {out : List (Fin count)}
    (success : resolve count refs = .ok out) : out.Sublist (List.finRange count) := by
  rw [← ((resolve_success_iff count refs out).mp success).2.2]
  exact List.filter_sublist

theorem resolve_binding_identity (rows : List α) {refs : List String}
    {out : List (Fin rows.length)} (success : resolve rows.length refs = .ok out)
    (i : Fin rows.length) :
    i ∈ out ↔ ((bind rows)[i.val]'(by simpa only [binding_length] using i.isLt)).1 ∈ refs := by
  rw [binding_at rows i.val i.isLt]
  exact resolve_selected_iff success i

theorem resolve_cardinality {count : Nat} {refs : List String} {out : List (Fin count)}
    (success : resolve count refs = .ok out) :
    out.length = refs.length ∧ 0 < out.length ∧ out.length ≤ count ∧ count ≤ maxObservations := by
  obtain ⟨⟨bound, valid, present⟩, nonempty, _⟩ := (resolve_success_iff count refs out).mp success
  have sub := resolve_source_order success
  have nodup := (List.nodup_finRange count).sublist sub
  have aliasesUnique : (out.map (fun i => alias i.val)).Nodup := by
    rw [List.nodup_iff_eq_of_getElem_eq]
    intro i j hi hj equal
    have hi' : i < out.length := by simpa using hi
    have hj' : j < out.length := by simpa using hj
    exact nodup.eq_of_getElem_eq hi' hj'
      (position_injective bound out[i] out[j] (by simpa using equal))
  have perm : (out.map (fun i => alias i.val)).Perm refs := by
    apply (List.perm_ext_iff_of_nodup aliasesUnique valid.2.1).2
    intro ref
    simp only [List.mem_map]
    constructor
    · rintro ⟨i, member, rfl⟩
      exact (resolve_selected_iff success i).1 member
    · intro member
      obtain ⟨i, eq⟩ := inventory_membership.mp (present ref member)
      let position : Fin count := ⟨i, eq.1⟩
      exact ⟨position, (resolve_selected_iff success position).2 (eq.2.symm ▸ member), eq.2⟩
  have length : out.length = refs.length := by simpa using perm.length_eq
  refine ⟨length, ?_, by simpa using sub.length_le, bound⟩
  simpa [length, List.length_pos_iff] using nonempty

theorem resolve_rejects_invalid {count : Nat} {refs : List String} {out : List (Fin count)}
    (invalid : count > maxObservations ∨ ¬ proposalValid refs ∨
      (∃ ref ∈ refs, ref ∉ inventory count) ∨ refs = []) :
    resolve count refs ≠ .ok out := by
  intro success
  obtain ⟨⟨bound, valid, present⟩, nonempty, _⟩ := (resolve_success_iff count refs out).mp success
  rcases invalid with large | bad | ⟨ref, inRefs, absent⟩ | empty
  · exact Nat.not_lt_of_ge bound large
  · exact bad valid
  · exact absent (present ref inRefs)
  · exact nonempty empty

end DynamisLM.ObservationBinding
