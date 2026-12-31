import RepyabilityProofs.CausesCalculator
import RepyabilityProofs.ListSets

/-!
# The calculator, as a program

It reads one diagram a line and prints one line for each:

    bits | m m ... | k pred ... ; name part k pred ... ; name part k pred ... ; ...

All are whole numbers. Part `i` works with chance `m / 2 ^ bits`, `m` the `i`-th of the second
field. The third field has the output first (its `k` and its predecessors) and then the vertices
in a topological order (name, part, `k` and predecessors). The predecessor `i` is the input.

It prints `R Q`, in hexadecimal: the reliability is `R / 2 ^ (bits * parts)` and the unreliability
`Q / 2 ^ (bits * parts)`, where `parts` is how many different parts the vertices stand for. A line
that it does not accept gives `refused` and why.

A fourth field gives groups of parts with common causes: a `;` between the groups and a `,` between
the outcomes of each, an outcome being its chance (over `2 ^ bits`) and the parts that it fails:

    bits | m m ... | k pred ... ; ... | w part part ... , w part ... ; w ...

One of a group's outcomes happens, so their chances add up to `2 ^ bits`. The answer is then over
`2 ^ (bits * (parts + groups))`.

And a line of two fields asks for the minimal path sets and cut sets:

    sets cap | k pred ... ; name part k pred ... ; ...

It prints the path sets, a `|` and the cut sets, each a whole number: part `i` is in it if bit `i` is
1. In place of a list it prints `many` if a step of it would look through more than `cap` sets.

What it runs is `calculate`, `calculateWith` and `listSets`, on whole numbers, once `isOrdered` has
accepted the order: `calculate_eq`, `calculateWith_eq`, `listSets_eq`, `listSets_nodup` and
`topological_of_isOrdered` say that the answers are right.
-/

open Repyability

/-- States in the order of their numbers, one after another. -/
def before (a b : Counted ℕ) : Bool :=
  match compare a.1 b.1 with
  | .lt => true
  | .gt => false
  | .eq => (compare a.2 b.2).isLE

def words (s : String) : List String := (s.splitOn " ").filter (· ≠ "")

def number (s : String) : Except String ℕ :=
  match s.toNat? with
  | some n => .ok n
  | none => .error s!"not a number: {s}"

def source (s : String) : Except String (Source ℕ) :=
  if s = "i" then .ok .input else .vertex <$> number s

/-- One vertex as read. -/
structure Line where
  name : ℕ
  part : ℕ
  k : ℕ
  pred : List (Source ℕ)
  deriving Inhabited

def vertexLine (s : String) : Except String Line :=
  match words s with
  | name :: part :: k :: pred => do
    return { name := ← number name, part := ← number part, k := ← number k,
             pred := ← pred.mapM source }
  | _ => .error s!"not a vertex: {s}"

/-- A diagram as read: its vertices in their order, and how many parts it has room for. -/
structure Read where
  diagram : Diagram ℕ ℕ
  order : List ℕ
  parts : ℕ

def graph (field : String) : Except String Read := do
  let output :: rest := field.splitOn ";" | .error "no output"
  let k :: pred := words output | .error "no k for the output"
  let k ← number k
  let pred ← pred.mapM source
  let lines ← rest.mapM vertexLine
  let size := lines.foldl (fun n v => max n (v.name + 1)) 0
  let table := lines.foldl (fun t v => t.set! v.name v) (Array.replicate size default)
  let sets := table.map fun v => v.pred.toFinset
  let out := pred.toFinset
  let D : Diagram ℕ ℕ :=
    { vertices := (lines.map (·.name)).toFinset
      pred := fun | .output => out | .vertex v => sets.getD v ∅
      k := fun | .output => k | .vertex v => (table.getD v default).k
      part := fun v => (table.getD v default).part }
  let order := lines.map (·.name)
  if !isOrdered D order then .error "the order is not topological"
  return { diagram := D, order, parts := lines.foldl (fun n v => max n (v.part + 1)) 0 }

def hexadecimal (n : ℕ) : String := String.ofList (Nat.toDigits 16 n)

/-- One group with common causes. -/
def causes (one : ℕ) (field : String) : Except String (SharedCause ℕ ℕ) := do
  let outcomes ← (field.splitOn ",").mapM fun s => do
    let chance :: parts := words s | .error "an outcome without a chance"
    return (← number chance, (← parts.mapM number).toFinset)
  if (outcomes.map (·.1)).sum ≠ one then .error "a group's outcomes do not add up to one"
  return { members := outcomes.foldl (fun all o => all ∪ o.2) ∅, outcomes }

/-- The reliability and the unreliability. -/
def chances (bits weights field : String) (groups : List String) : Except String String := do
  let [bits] := words bits | .error "not one number of bits"
  let one := 2 ^ (← number bits)
  let weights := (← (words weights).mapM number).toArray
  let read ← graph field
  if weights.size < read.parts then .error "a part without a chance"
  if weights.any fun m => one < m then .error "a chance above 1"
  let p := fun i => weights.getD i 0
  let q := fun i => one - weights.getD i 0
  let groups ← groups.mapM (causes one)
  let (works, fails) :=
    if groups.isEmpty then calculate read.diagram p q before read.order
    else calculateWith read.diagram one p q groups before read.order
  return s!"{hexadecimal works} {hexadecimal fails}"

/-- The minimal path sets and cut sets. -/
def sets (cap field : String) : Except String String := do
  let ["sets", cap] := words cap | .error "neither three fields nor 'sets' and a cap"
  let cap ← number cap
  let read ← graph field
  let list := fun paths => match listSets read.diagram paths cap read.order with
    | some sets => " ".intercalate (sets.map toString)
    | none => "many"
  return s!"{list Bool.true}|{list Bool.false}"

/-- The answer to one line. -/
def answer (line : String) : Except String String :=
  match line.splitOn "|" with
  | [cap, field] => sets cap field
  | [bits, weights, field] => chances bits weights field []
  | [bits, weights, field, groups] => chances bits weights field (groups.splitOn ";")
  | _ => .error "not two, three or four fields"

def main : IO Unit := do
  let input ← IO.getStdin
  let output ← IO.getStdout
  repeat
    let line ← input.getLine
    if line.isEmpty then break
    if (words line.trimAscii.toString) = [] then continue
    match answer line.trimAscii.toString with
    | .ok s => output.putStrLn s
    | .error e => output.putStrLn s!"refused: {e}"
    output.flush
