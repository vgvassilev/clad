//===--- Analyses.td - what clad's analyses look for ------*- tablegen -*-===//
//
// The one place clad's analyses are described: which analyses there are, what
// construct each one can act on, every way an input can miss that construct,
// the wording of every message they emit, and the documentation a reader gets
// sent to.
//
// To add an analysis, write one def:
//
//   def MyAnalysis : Analysis</*name=*/"mine", /*legacy=*/"mine",
//                             /*onByDefault=*/0, /*requestBit=*/13,
//                             "skips the adjoint of a value nobody reads">;
//
// and build. That is the whole of it. The def gives you
//
//   -fenable-analysis=mine / -fdisable-analysis=mine   the command line
//   -enable-mine / -disable-mine                       the older spelling
//   clad::opts::enable_mine / disable_mine             one request
//   Options::EnableMyAnalysisAnalysis                  what was asked for
//   DiffRequest::EnableMyAnalysisAnalysis              what a request carries
//   a line on -help, and a row on the reference page
//
// What it does not give you is anything that runs the analysis: that is code,
// and each analysis is different.
//
// A fallback -- what clad does where it cannot differentiate something -- is
// written the same way, with a Fallback def, and takes a pair of positions
// from the same space.
//
// The number is a position, not a value, and the only part to choose. The
// defs below are written in position order and say where the free ones start;
// put the new one there, in order. A number that is already spoken for, by an
// analysis or by an option clad::opts spells out, is an error naming what took
// it rather than a quiet collision.
//
// Five files are rendered from it, none of them committed. The three headers
// are built before anything that expands them, into the build directory:
//
//   include/clad/Differentiator/Analyses.def   the analyses
//   lib/Differentiator/AnalysisDescs.def       the constructs and their misses
//   lib/Differentiator/Diagnostics.def         the messages
//
// and the two pages where the documentation is built:
//
//   docs/userDocs/source/user/Analyses.rst     the page reports link to
//   docs/userDocs/source/user/Diagnostics.rst  the messages, as a reference
//
//===----------------------------------------------------------------------===//

// An analysis clad can run. Every one of them is optional: it may change the
// code clad generates, never the values that code computes. With all of them
// off clad must still produce a correct derivative, only a more conservative
// one.
class Analysis<string name, string legacy, bit onByDefault, int requestBit,
               string summary> {
  // How the analysis is named to users, as -fdisable-analysis takes it.
  string Name = name;
  // Suffix of two things that spell an analysis the older way: the original
  // -enable-<legacy>/-disable-<legacy> pair, which -fenable-analysis=<name>
  // has since replaced, and clad::opts::enable_<legacy>, which it has not.
  // The second is public API -- a user writes clad::opts::enable_va -- so
  // this is not free to follow Name even once the flags go.
  string Legacy = legacy;
  // Whether it runs when no switch selects it.
  bit Default = onByDefault;
  // Where clad::opts::enable_<legacy> sits in the bitmask a request carries,
  // counted from ORDER_BITS; disable_<legacy> takes the bit above it. A
  // position, not a value: the two are OR-able once shifted, these numbers
  // are not.
  //
  // They are baked into every translation unit that names one, so a number is
  // never reused and never changes. Pick any free pair from the list below
  // and clad-tblgen will tell you if it is taken, by an analysis or by one of
  // the options CladConfig.h writes out by hand -- those are the Reserved
  // entries, there so that the list is the whole space.
  int RequestBit = requestBit;
  // One line for -help.
  string Summary = summary;
}

// Something clad can do where it cannot differentiate a call: a function with
// no body, say. Unlike an analysis a fallback changes the values a derivative
// computes -- it is an approximation, or the decision not to make one -- so it
// is never folded into -fdisable-analysis=all, and is switched on its own:
//
//   -f<name> / -fno-<name>                  the command line, the last decides
//   clad::opts::enable_<opt> / disable_<opt> one request
//   Options::Enable<Id>Fallback             what was asked for
//   DiffRequest::Enable<Id>Fallback         what a request carries
//
// where <opt> is <name> with its dashes made underscores.
class Fallback<string name, bit onByDefault, int requestBit, string summary> {
  // How the command line spells it, after -f and -fno-.
  string Name = name;
  // Whether clad falls back when no switch says otherwise.
  bit Default = onByDefault;
  // Where clad::opts::enable_<opt> sits, as an analysis' RequestBit does;
  // disable_<opt> takes the bit above it.
  int RequestBit = requestBit;
  // One line for -help: what clad does when it falls back.
  string Summary = summary;
}

// A clad::opts bit that something other than an analysis has taken. These
// four are generated into the enum like the analyses are, and are here for
// the same reason: so a position is spoken for in one place, and so the check
// that hands them out can see the whole space and name what took the number
// you picked.
class Reserved<int firstBit, string name> {
  int FirstBit = firstBit;
  string Name = name;
}

// The positions, in order, so that a free one can be seen. An analysis takes
// two, the one it names and the one above it; a reserved option takes one.
// Reading order is for us -- clad-tblgen sorts by position, so a def may go
// anywhere.
def : Reserved</*firstBit=*/0, /*name=*/"use_enzyme">;
def : Reserved</*firstBit=*/1, /*name=*/"vector_mode">;
def TBR : Analysis</*name=*/"tbr", /*legacy=*/"tbr", /*onByDefault=*/1,
                   /*requestBit=*/2,
                   "skips storing a value whose reverse sweep can recover it">;
def : Reserved</*firstBit=*/4, /*name=*/"diagonal_only">;
def Varied : Analysis</*name=*/"activity", /*legacy=*/"va", /*onByDefault=*/0,
                      /*requestBit=*/5,
                      "skips the adjoint of a value no input can vary">;
// 7 was clad::immediate_mode, which clad now works out for itself.
def Liveness : Analysis</*name=*/"liveness", /*legacy=*/"liveness",
                        /*onByDefault=*/1, /*requestBit=*/7,
                        "skips forward work whose result nothing reads">;
def Useful : Analysis</*name=*/"useful", /*legacy=*/"ua", /*onByDefault=*/0,
                      /*requestBit=*/9,
                      "skips the adjoint of a value no output depends on">;
def Loop : Analysis</*name=*/"loop", /*legacy=*/"loop", /*onByDefault=*/1,
                    /*requestBit=*/11,
                    "proves what a function's counted loops allow: a trip "
                    "count the reverse sweep recomputes, and the range of a "
                    "pointer parameter the body writes">;
def NumericalDiff : Fallback</*name=*/"numerical-diff-fallback", /*onByDefault=*/1,
                             /*requestBit=*/13,
                             "approximates the callee's derivative by "
                             "central differences">;
// 15 and up are free.

// One way an input can miss a construct. Detail says what the code does instead,
// in one short sentence about that code -- not about the analysis, which the
// reader does not have to know anything about to act on it. It is printed as
// the first note of a report and listed on the construct's documentation page.
class Miss<string detail> {
  string Detail = detail;
}

def IndexNotCounted : Miss<"no counted loop steps the index of this write">;
def IndexNotUnderstood : Miss<"the index is neither a constant nor a variable">;
def WritesDisagree : Miss<"two writes here cover ranges that are not one range">;
def BoundNotUsable : Miss<"the bound is neither a parameter nor a constant, so "
                          "a caller cannot work it out">;
def OpaqueWrite : Miss<"this writes through a pointer that cannot be traced "
                       "back to a parameter">;
def NoDefinition : Miss<"this function has no body in this file">;

def CondNotComparison : Miss<"the condition is not a comparison">;
def CondNotBelow : Miss<"the comparison is not < or <=">;
def IndexNotVariable : Miss<"the left side of the comparison is not a variable">;
def IndexNotInteger : Miss<"the index is not an integer">;
def NoStart : Miss<"the header gives the index no start value">;
def StepNotOne : Miss<"the increment does not step the index by one">;
def FunctionReturnsEarly : Miss<"the function can return before reaching this "
                                "loop">;
def BodyExitsEarly : Miss<"the body can leave the loop early">;
def BodyMovesIndex : Miss<"the body assigns the index too">;
def StartNotStable : Miss<"the start value is written elsewhere in the "
                          "function">;
def BoundNotStable : Miss<"the bound is written elsewhere in the function">;
def CountNotLiteral : Miss<"the start or the bound is not a literal, so the "
                           "count is not known until run time">;

def ElementIsNotANumber : Miss<"one element of this is not a number, and a "
                               "register holds no more than one">;
def SubscriptsDiffer : Miss<"this is read at more than one index in the loop">;
def ArrayIsWritten : Miss<"the loop writes this too">;
def ArrayIsLocal : Miss<"this is declared inside the loop, so each iteration "
                        "gets a fresh one and its adjoint starts again">;
def ArrayEscapes : Miss<"this is used somewhere other than as the base of a "
                        "subscript, so something else may reach its adjoint">;
def IndexIsWritten : Miss<"the index reads a variable the loop writes, so it "
                          "is not the same element every iteration">;

def CalleeHasNoBody : Miss<"this function has no body in this file, so there "
                           "is nothing to read to find out which arguments it "
                           "reads">;

def UnreadCalleeHasNoBody : Miss<"the callee has no body in this file, so "
                                 "what else it changes is not known">;
def WrittenObjectEscapes : Miss<"the function takes the address of something "
                                "this call writes, so a read through it cannot "
                                "be ruled out">;
def WrittenObjectHoldsPointer : Miss<"this call writes into an object that holds "
                                     "a pointer, so it may change memory outside "
                                     "it">;
def CalleeWritesThroughPointer : Miss<"the callee writes through a pointer "
                                      "argument">;
def CalleeWritesGlobal : Miss<"the callee, or a function it calls, writes a "
                              "global">;
def CalleeCallsIndirectly : Miss<"the callee, or a function it calls, calls "
                                 "through a pointer, so what it writes is not "
                                 "known">;

def OutputUsedOtherwise : Miss<"this pointer is used other than to store into "
                               "one of its elements">;
def StoredValueReadsMemory : Miss<"the value stored is not a plain sum of "
                                  "elements, so its reverse sweep reads "
                                  "memory">;
def OtherMemoryRead : Miss<"this reads memory a store through a pointer "
                           "parameter may change">;
def StoreInExpression : Miss<"this store is part of a larger expression, "
                             "which runs as a whole">;
def IndexChangesState : Miss<"the index of this store changes something too">;

// One message clad emits. The wording is user-facing: worth reviewing on its
// own, worth quoting in the documentation without drifting, and worth finding
// when someone asks what clad says about a subject. Text takes clang's %0
// placeholders, filled in at the site that emits it.
//
// Only the messages the analyses emit are here so far. The rest are still
// literals at their sites and move over as they are touched. A message gets
// no code when it moves: a CLAD number is the anchor of a documentation
// section, and it is the construct that has one to send a reader to, not the
// sentence announcing it. Clang numbers none of its own diagnostics either.
class Diagnostic<string severity, string text> {
  // Remark, Note, Warning or Error, spelled as clang::DiagnosticsEngine does.
  string Severity = severity;
  string Text = text;
}

// What an analysis left in the derivative, and why.
def remark_construct_cost : Diagnostic<"Remark", "%0">;
def remark_construct_cost_for : Diagnostic<"Remark", "'%0': %1">;
def note_construct_miss : Diagnostic<"Note", "%0">;
def note_construct_fix :
    Diagnostic<"Note", "to avoid this, make it %0 (CLAD%1)">;
def note_analysis_off :
    Diagnostic<"Note", "the %0 analysis is off (-fdisable-analysis=%0)">;

// A value the reverse sweep cannot recompute, so the forward sweep stores it.
def remark_value_kept :
    Diagnostic<"Remark", "clad keeps this value for the reverse sweep">;
def note_tbr_could_not_prove :
    Diagnostic<"Note", "to-be-recorded analysis could not show it unused">;
def note_tbr_disabled :
    Diagnostic<"Note", "to-be-recorded analysis is disabled">;
def note_derivative_requested :
    Diagnostic<"Note", "in the derivative of '%0' requested here">;
def note_kept_value_is :
    Diagnostic<"Note", "the value kept is the one this expression had">;

// Where a hand-written derivative would do much less work (-Rclad-perf).
def remark_perf_replay :
    Diagnostic<"Remark", "the pullback of %0 runs its forward work again, about "
                         "%1%% of the work of the gradient of %2">;
def note_perf_replayed : Diagnostic<"Note", "it runs %0 again">;
def note_perf_replayed_body :
    Diagnostic<"Note", "it runs the loops and arithmetic of its own body again">;
def note_perf_split :
    Diagnostic<"Note", "a hand-written '%0_reverse_forw' that hands its "
                       "pullback what it needs through clad::pullback_state "
                       "runs it once">;
def remark_perf_structure :
    Diagnostic<"Remark", "%0 is constant except %1 of its %2 entries, which its "
                         "derivative treats as all varying, about %3%% of the "
                         "work of the gradient of %4">;
def note_perf_structure :
    Diagnostic<"Note", "a hand-written pullback of %0 that touches only those "
                       "entries skips the rest">;

// A call to a function clad cannot differentiate, and what it does instead.
def warn_undefined_function :
    Diagnostic<"Warning", "attempted differentiation of function %0 without "
                          "definition and no suitable overload was found in "
                          "namespace 'custom_derivatives'">;
def note_numdiff_not_viable :
    Diagnostic<"Note", "numerical differentiation is not viable for %0; "
                       "considering %0 as 0">;
def note_numdiff_fallback :
    Diagnostic<"Note", "falling back to numerical differentiation for %0 "
                       "since no suitable overload was found and clad could "
                       "not derive it; -fno-numerical-diff-fallback turns this off">;
def note_numdiff_off :
    Diagnostic<"Note", "the numerical-diff fallback is off for this request; "
                       "considering %0 as 0">;
// Two requests for one derivative that disagree on a fallback. Clad names a
// derivative after the function and the mode alone, so it cannot generate
// both -- and a function reached from several requests, a helper they share,
// gets one derivative that all of them use.
def err_fallback_conflict :
    Diagnostic<"Error", "the derivative of %0 is already generated with %1 "
                        "%select{off|on}2; every request that reaches %0 "
                        "uses that one derivative, so they have to ask for "
                        "the fallback the same way">;
// The macro that used to turn the numerical-diff fallback off. Ignored, it
// would turn it back on without a word.
def err_no_num_diff_macro :
    Diagnostic<"Error", "CLAD_NO_NUM_DIFF no longer turns the numerical-diff "
                        "fallback off; pass -fno-numerical-diff-fallback to clad "
                        "instead (-Xclang -plugin-arg-clad -Xclang "
                        "-fno-numerical-diff-fallback)">;

// A construct an analysis can act on.
class Desc<Analysis analysis, int number, string name, string cost> {
  // Which analysis acts on it.
  Analysis Owner = analysis;
  // The number a report prints for it, as CLAD1001 and up, and the anchor of
  // its section in the generated documentation. A code is never reused and never
  // changes: it is what a reader searches for and what a build log keeps.
  int Code = number;
  // How the construct is named to users, article included: a report reads it as
  // "make it <Name>".
  string Name = name;
  // What clad emits where the construct is missed, in the code's terms: the extra
  // work the reader is paying for. It is the report's first line.
  string Cost = cost;
  // Every way an input can miss it, in the order the page lists them.
  list<Miss> Misses = [];
  // The section of the documentation about it, in reStructuredText. What to
  // write for the construct, and why clad wants it, belong here, where there is
  // room for an example; a diagnostic has none. The ways to miss it are
  // appended to this from Misses.
  string Doc = "";
}

def CountedLoop : Desc<Loop, 1001, "a counted loop",
                        "clad adds a counter to this loop and increments it "
                        "every iteration"> {
  let Misses = [CondNotComparison, CondNotBelow, IndexNotVariable,
                IndexNotInteger, NoStart, StepNotOne, FunctionReturnsEarly,
                BodyExitsEarly, BodyMovesIndex, StartNotStable, BoundNotStable];
  let Doc = [{
An integer index stepped by one, from a start up to a bound, where nothing
else in the function writes the start, the bound or the index::

  for (int i = 0; i < n; i++)     // counted, as long as the body leaves n and i alone
    s += x[i] * y[i];

The reverse sweep of a loop has to run as many times as the loop did. For a
counted loop clad works that number out from the bounds, so the forward
sweep carries nothing. Otherwise it adds a counter, increments it every
iteration, and for a nested loop pushes each count onto a tape, which
allocates::

  int k = n;
  for (int i = 0; i < k; i++) {   // not counted: the body writes k
    s += x[i];
    k = k - 1;
  }

Rewriting the second loop to run to a bound nothing else touches is what
makes the counter go away.
}];
}

def BroadcastRead : Desc<Loop, 1002, "a broadcast read",
                          "clad adds to this adjoint in memory on every "
                          "iteration, which keeps the loop from vectorising"> {
  let Misses = [ElementIsNotANumber, SubscriptsDiffer, ArrayIsWritten,
                ArrayIsLocal, ArrayEscapes, IndexIsWritten];
  let Doc = [{
An element read on every iteration at an index the loop never moves, and
read nowhere else in the loop::

  for (int j = 0; j < n; j++)
    s += x[i] * w[j];             // x[i] is a broadcast read of the j loop

The adjoint of a broadcast read is a sum over the loop. Clad keeps that sum
in a register and adds it to memory once after the loop. Accumulated in
place instead, it is a store to an address that does not change, and that
one store is what stops the loop vectorising: LLVM reports it as a *write to
a loop invariant address*::

  for (int j = 0; j < n; j++)
    s += x[0] * x[j];             // x is read at two indices, so neither moves

A read the loop's own index moves is not a broadcast read at all, and clad
says nothing about it.
}];
}

def BoundedWrite : Desc<Loop, 1003, "a bounded write",
                         "clad watches every address written here instead of "
                         "copying one range"> {
  let Misses = [IndexNotCounted, IndexNotUnderstood, WritesDisagree,
                BoundNotUsable, OpaqueWrite, NoDefinition];
  let Doc = [{
A write through a pointer parameter whose range clad can express in that
function's own parameters::

  void subtract(int d, const double* x, const double* y, double* out) {
    for (int i = 0; i < d; i++)
      out[i] = x[i] - y[i];       // out is written over [0, d)
  }

A call site that knows the range copies it once before the call and restores
it after. Without it, clad falls back to watching every address the callee
writes, which costs a record per element and a scan per restore.

The range has to be one range, over an index some counted loop steps, up to
a bound the caller can work out: another parameter, or a constant.
}];
}

def ArrayRecord : Desc<Loop, 1005, "a loop with a literal count",
                        "clad pushes what this loop stores onto a tape and "
                        "pops it back, instead of keeping it in an array "
                        "indexed by the loop"> {
  let Misses = [CountNotLiteral];
  let Doc = [{
A counted loop whose start and bound are both literals::

  for (int i = 0; i < 15; i++)    // fifteen iterations, known while compiling
    t = f(x, i);                   // t's fifteen values live in an array

What the body stores for the reverse sweep, one value per iteration, takes
a slot in an array of that many at the loop's index, and the reverse sweep
reads it back by the same index, rather than pushing it onto a tape and
popping it. The optimiser then sees an array where it saw calls into a
tape. A loop clad cannot count, or one whose count is known only at run
time, keeps the tape.
}];
}

def TransparentCall : Desc<TBR, 1004, "a call clad can look inside",
                            "clad saves every argument of this call for the "
                            "reverse sweep"> {
  let Misses = [CalleeHasNoBody];
  let Doc = [{
A direct call to a function with a body in this file.

The to-be-recorded analysis decides which values the reverse sweep will read
back, so that the forward sweep saves only those. At a call it needs to know
which arguments the callee reads and which it writes, and it learns that by
analysing the callee. Where it cannot, every argument is saved.

Moving the definition into a header, or calling the function directly rather
than through a pointer, is what lets the analysis see it.
}];
}

def UnreadCall : Desc<Liveness, 1006, "a call whose results nothing reads",
                      "clad runs this call in the forward sweep, although "
                      "nothing reads what it computes there"> {
  let Misses = [UnreadCalleeHasNoBody, WrittenObjectEscapes,
                WrittenObjectHoldsPointer, CalleeWritesThroughPointer,
                CalleeWritesGlobal, CalleeCallsIndirectly];
  let Doc = [{
A call, as a statement of its own, that changes only variables of the
function passed to it by reference or by address, none of which a later
statement reads::

  void twice(State& s, double k) {
    step(s, k);
    step(s, k);   // nothing reads s after this call
  }

  double cost(double x) {
    double err;
    objective(x, &err);   // only the return reads err
    return err;
  }

In a gradient or a pullback, ``return err;`` does not count as a read: the
derivative does not return the value.

The reverse sweep puts back what such a call changed before it runs the
call's pullback, and the pullback works out again whatever it needs. So the
forward sweep has no reason to run the call: clad leaves it out.

Clad has to be sure nothing else sees the call's effects. A call stays when
it has no body in this file, writes through a pointer, writes a global, or
writes into an object that holds a pointer, or when the function takes the
address of what the call writes anywhere but in the call's arguments. A call that changes none of the function's
variables stays too: what it is for, such as printing, is not something clad
can see. For the functions such a call calls in turn, clad assumes, as the
to-be-recorded analysis does, that a function without a body writes only
through its arguments.
}];
}

def OutputStore : Desc<Liveness, 1007, "a store only the caller reads",
                       "clad runs the stores of this function again in its "
                       "pullback, although only the caller reads them"> {
  let Misses = [OutputUsedOtherwise, StoredValueReadsMemory, OtherMemoryRead,
                StoreInExpression, IndexChangesState];
  let Doc = [{
A store into an element of a pointer parameter, in a function that reads
memory only to make such stores::

  void copy(double* dst, const double* src, int n) {
    for (int i = 0; i < n; i++)
      dst[i] = src[i];            // only the caller reads dst
  }

The pullback of such a function needs none of what it stores: the reverse
sweep of ``dst[i] = src[i]`` moves the adjoint of ``dst[i]`` to ``src[i]``
without reading either. Its caller puts back what the call wrote wherever
it reads it. So clad leaves the stores out of the pullback, and the pullback
touches no memory but the adjoints.

That holds however dst and src overlap, as long as the function reads memory
nowhere else, and each value it stores is a sum of elements and of terms
that read no memory. A product would have a reverse sweep that reads its
factors, which may be what an earlier store wrote::

  void scale(double* out, const double* x, const double* k, int n) {
    for (int i = 0; i < n; i++)
      out[i] = x[i] * k[i];       // the reverse sweep reads x[i] and k[i]
  }

Declaring every pointer parameter ``__restrict`` says they do not overlap,
and then the stores into a parameter used nowhere else are left out too.
}];
}

// What is generated, and in which order.
def Clad {
  list<Desc> Descs = [CountedLoop, BroadcastRead, BoundedWrite,
                      TransparentCall, ArrayRecord, UnreadCall, OutputStore];
  list<Diagnostic> Diagnostics = [remark_construct_cost,
                                  remark_construct_cost_for,
                                  note_construct_miss, note_construct_fix,
                                  note_analysis_off, remark_value_kept,
                                  note_tbr_could_not_prove, note_tbr_disabled,
                                  note_derivative_requested,
                                  note_kept_value_is, remark_perf_replay,
                                  note_perf_replayed, note_perf_replayed_body,
                                  note_perf_split,
                                  remark_perf_structure, note_perf_structure,
                                  warn_undefined_function,
                                  note_numdiff_not_viable,
                                  note_numdiff_fallback, note_numdiff_off,
                                  err_fallback_conflict,
                                  err_no_num_diff_macro];
  string Title = "What the analyses look for";
  string Overview = [{
Clad generates a correct derivative for any code it can differentiate. How
fast that derivative is depends on what its analyses can prove about the
code, and each analysis proves it by recognising a *construct*: a pattern it
knows how to exploit. Code that fits a construct gets the cheaper derivative.
Code that does not still gets a correct one, built the conservative way.

This page lists the constructs, what each one buys, and what clad emits instead
when your code misses it. Each construct has a code, ``CLAD1001`` and up, which
its reports print and which never changes; one section here per code.

Seeing what clad declined
=========================

Ask an analysis to report what it looked for and did not find::

  clang -fplugin=clad.so -Xclang -plugin-arg-clad -Xclang -Rclad-analysis=loop ...

The name is one of ``tbr``, ``activity``, ``useful`` and ``loop``, the same
names ``-fdisable-analysis=`` takes. Each report reads the same way: what
clad had to emit, what in the code forced it, and what to write instead.

.. code-block:: none

  gmm.cpp:53:3: remark: clad adds a counter to this loop and increments it every iteration
  gmm.cpp:53:23: note: the bound is written elsewhere in the function
  gmm.cpp:53:3: note: to avoid this, make it a counted loop (CLAD1001)

The caret of the first note is on what caused it, which is not always where
the cost lands. Above, the cost is the loop; the cause is its bound.

To check whether an analysis is behind a wrong derivative, turn it off with
``-fdisable-analysis=<name>``, or turn off all of them with
``-fdisable-analysis=all``. Every analysis is optional by construction: with
all of them off clad still computes the same values, only more slowly. If a
derivative changes when you disable one, that is a bug in clad, and a good
bug report.
}];
}
