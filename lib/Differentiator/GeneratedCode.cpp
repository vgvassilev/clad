#include "GeneratedCode.h"

#include "clad/Differentiator/DiffPlanner.h"

#include "clang/AST/Decl.h"
#include "clang/AST/Expr.h"
#include "clang/AST/Stmt.h"
#include "clang/Basic/Diagnostic.h"
#include "clang/Basic/SourceLocation.h"
#include "clang/Basic/SourceManager.h"
#include "clang/Sema/Sema.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

using namespace clang;

namespace clad {

GeneratedCode::Chunk& GeneratedCode::makeChunk(unsigned TextBytes) {
  SourceManager& SM = m_Sema.getSourceManager();
  const std::string Name = nextName();
  auto Owned = llvm::WritableMemoryBuffer::getNewUninitMemBuffer(
      TextBytes + kSlotsPerChunk, Name);
  char* Start = Owned->getBufferStart();
  // A blank line everywhere until code is printed over it: every slot has to
  // be a line of its own, and uninitialised bytes would otherwise reach
  // whoever reads this.
  std::memset(Start, '\n', TextBytes + kSlotsPerChunk);

  // Entered from the main file, the way clang-repl enters its input. A chunk
  // outside the include tree cannot be ordered against anything inside it:
  // isBeforeInTranslationUnit runs out of shared parents and reports
  // "Unsortable locations found", which clad hits whenever it sorts a
  // derivative against a pragma.
  Chunk C;
  C.File = SM.createFileID(std::move(Owned), SrcMgr::C_User,
                           /*LoadedID=*/0, /*LoadedOffset=*/0,
                           SM.getLocForStartOfFile(SM.getMainFileID()));
  C.Name = Name;
  C.Text = Start;
  C.Capacity = TextBytes;
  m_ChunkList.push_back(std::move(C));
  return m_ChunkList.back();
}

SourceLocation GeneratedCode::nextLoc() {
  if (m_Used == kSlotsPerChunk) {
    makeChunk(kSlotsPerChunk * kTextBytesPerSlot);
    m_Used = 0;
  }
  Chunk& C = m_ChunkList.back();
  ++C.Slots;
  // Slots sit behind the code. Signed because that is what getLocWithOffset
  // takes; a chunk is small enough that the offset always fits.
  return m_Sema.getSourceManager()
      .getLocForStartOfFile(C.File)
      .getLocWithOffset(static_cast<int>(C.Capacity + m_Used++));
}

void GeneratedCode::setFileBase(llvm::StringRef Dir, llvm::StringRef Unit) {
  if (Unit.empty())
    return; // Nothing to name them after; leave them anonymous.
  // Left exactly as it was given. A relative name is written relative to the
  // working directory and read back against the compilation directory the
  // line table records, which is the same place; making it absolute here
  // would only put this machine's paths in the debug information.
  llvm::SmallString<128> Path(Dir);
  llvm::sys::path::append(Path, llvm::sys::path::filename(Unit));
  m_FileBase = std::string(Path);
}

std::string GeneratedCode::nextName() const {
  // Named apart from the chunks before it. Every chunk numbers its lines
  // from 1 and the line table keys a file by name, so two chunks sharing a
  // name would put two statements at the same position.
  const size_t N = m_ChunkList.size() + 1;
  if (m_FileBase.empty())
    return N == 1 ? "<clad generated code>"
                  : "<clad generated code #" + std::to_string(N) + ">";
  return N == 1 ? m_FileBase + ".clad.cpp"
                : m_FileBase + ".clad." + std::to_string(N) + ".cpp";
}

void GeneratedCode::writeChunksToFiles(DiagnosticsEngine& Diags) const {
  if (m_FileBase.empty())
    return;
  const SourceManager& SM = m_Sema.getSourceManager();
  for (const Chunk& C : m_ChunkList) {
    if (!C.Used)
      continue;
    std::error_code EC;
    llvm::raw_fd_ostream Out(C.Name, EC, llvm::sys::fs::OF_Text);
    if (EC) {
      unsigned ID = Diags.getCustomDiagID(
          DiagnosticsEngine::Warning,
          "could not write the generated source to '%0': %1");
      Diags.Report(ID) << C.Name << EC.message();
      continue;
    }
    // The whole buffer, blank lines after the code and all: the line table
    // carries a checksum of what the compiler read, and a debugger that finds
    // a file with another one warns that the source has changed since.
    Out << SM.getBufferData(C.File);
  }
}

GeneratedCode::Chunk* GeneratedCode::chunkFor(clang::SourceLocation Loc) {
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
  return const_cast<Chunk*>(
      static_cast<const GeneratedCode*>(this)->chunkFor(Loc));
}

const GeneratedCode::Chunk*
GeneratedCode::chunkFor(clang::SourceLocation Loc) const {
  if (Loc.isInvalid())
    return nullptr;
  FileID File = m_Sema.getSourceManager().getFileID(Loc);
  for (const Chunk& C : m_ChunkList)
    if (C.File == File)
      return &C;
  return nullptr;
}

GeneratedCode::Placement GeneratedCode::addText(SourceLocation Anchor,
                                                llvm::StringRef Text) {
  Chunk* C = chunkFor(Anchor);
  if (!C || Text.empty())
    return {};
  SourceManager& SM = m_Sema.getSourceManager();
  // A trailing newline so the next derivative starts on a line of its own
  // rather than continuing this one.
  const size_t Need = Text.size() + 1;
  if (Need > C->Capacity - C->Used) {
    // A derivative with more nodes than a chunk holds runs its slots on into
    // the next chunks, and its code can outgrow the room in any one of them.
    // Give it a chunk of its own, big enough. Its slots stay where they were,
    // so a note cannot name a line of this one and only the diagnostics get
    // the code; that is still better than a derivative nothing can show.
    C = &makeChunk(static_cast<unsigned>(Need));
    // The next slot starts a chunk again, so nothing is handed out of this
    // one and it stays what it is: somewhere to put code.
    m_Used = kSlotsPerChunk;
  }
  const unsigned At = C->Used;
  const unsigned First = C->NextLine;
  // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  std::memcpy(C->Text + At, Text.data(), Text.size());
  // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  C->Text[At + Text.size()] = '\n';
  C->Used += static_cast<unsigned>(Need);
  // Printing over blank lines removes newlines, so the lines after this one
  // move up. Only lines nothing has been printed on yet, so nothing already
  // placed moves.
  C->NextLine += static_cast<unsigned>(Text.count('\n')) + 1;
  return {
      SM.getLocForStartOfFile(C->File).getLocWithOffset(static_cast<int>(At)),
      First};
}

llvm::StringRef GeneratedCode::textAt(Placement P, unsigned Size) const {
  const Chunk* C = chunkFor(P.Loc);
  if (!C)
    return {};
  const unsigned At = m_Sema.getSourceManager().getFileOffset(P.Loc);
  // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  return llvm::StringRef(C->Text + At, std::min(Size, C->Capacity - At));
}

void GeneratedCode::assign(SourceLocation Begin, SourceLocation End,
                           unsigned Line) {
  Chunk* C = chunkFor(Begin);
  if (!C || !Line)
    return;
  SourceManager& SM = m_Sema.getSourceManager();
  const unsigned First = SM.getFileOffset(Begin);
  // An end in another chunk says nothing about this one; keep to the slot
  // the range started at.
  unsigned Last = First;
  if (End.isValid() && chunkFor(End) == C)
    Last = std::max(First, SM.getFileOffset(End));

  // Slots only: the range comes from nodes, which never sit in the code.
  C->SlotLine.resize(C->Slots, 0);
  for (unsigned O = First; O <= Last; ++O) {
    const unsigned I = O - C->Capacity;
    if (I < C->SlotLine.size())
      C->SlotLine[I] = Line;
  }
}

void GeneratedCode::forgetLineTables() {
  SourceManager& SM = m_Sema.getSourceManager();
  // The line table is a cache the SourceManager fills on demand, so dropping
  // it only means the next question is answered by reading the buffer again.
  for (const Chunk& C : m_ChunkList)
    SM.getSLocEntry(C.File).getFile().getContentCache().SourceLineCache =
        SrcMgr::LineOffsetMapping();
  // It also remembers the answer it last gave, to start the next search near
  // it. That answer came from a table just dropped, so ask about another file
  // to make the next question about these start over.
  SM.getLineNumber(SM.getMainFileID(), 0);
}

void GeneratedCode::present() {
  SourceManager& SM = m_Sema.getSourceManager();
  for (Chunk& C : m_ChunkList) {
    if (C.Presented)
      continue; // Its notes are in, and a second pass would go backwards.
    C.Presented = true;
    C.SlotLine.resize(C.Slots, 0);
    const SourceLocation Base = SM.getLocForStartOfFile(C.File);
    // Line 1 until told otherwise, so a slot nobody described points at the
    // start of the code rather than past its end.
    unsigned Line = 1;
    for (unsigned I = 0; I != C.Slots; ++I) {
      if (C.SlotLine[I])
        Line = C.SlotLine[I];
      // Line + 1 because a note reads as #line does: it gives the number of
      // the line after it, and each slot is a line.
      SM.AddLineNote(Base.getLocWithOffset(static_cast<int>(C.Capacity + I)),
                     Line + 1,
                     /*FilenameID=*/-1, /*IsFileEntry=*/false,
                     /*IsFileExit=*/false, SrcMgr::C_User);
    }
  }
}

const Stmt* GeneratedCode::currentStatement() const {
  for (auto It = m_Statements.rbegin(); It != m_Statements.rend(); ++It) {
    const SourceLocation Loc = (*It)->getBeginLoc();
    if (Loc.isValid() && !owns(Loc))
      return *It;
  }
  return nullptr;
}

GeneratedCodeDiagnostics::GeneratedCodeDiagnostics(
    GeneratedCode& Code, clang::DiagnosticsEngine& Diags,
    const DiffRequest& Request)
    : m_Code(Code), m_Diags(Diags) {
  if (Code.m_Holding || !Diags.getClient())
    return;
  Code.m_Holding = true;

  // Point at the call that asked for the derivative. One clad asked for
  // itself has no call; point at the function, whose name may be one clad
  // made up.
  if (const FunctionDecl* FD = Request.Function) {
    if (Request.CallContext) {
      m_WhereAt = Request.CallContext->getBeginLoc();
      m_Where =
          "in the derivative of '" + FD->getNameAsString() + "' requested here";
    } else {
      m_WhereAt = FD->getLocation();
      m_Where = "in a derivative of this function that clad asked for itself";
    }
    // A note has to point at the user's code.
    if (m_WhereAt.isInvalid() || Code.hasNoLine(m_WhereAt))
      m_Where.clear();
  }

  // The engine keeps pointing at its consumer when it stops owning it.
  m_Client = Diags.getClient();
  m_OwnedClient = Diags.takeClient();
  Diags.setClient(this, /*ShouldOwnClient=*/false);
}

GeneratedCodeDiagnostics::~GeneratedCodeDiagnostics() {
  if (!m_Client)
    return;
  m_Code.m_Holding = false;
  const bool Owned = m_OwnedClient != nullptr;
  m_Diags.setClient(Owned ? m_OwnedClient.release() : m_Client, Owned);

  const unsigned NoteID =
      m_Diags.getCustomDiagID(DiagnosticsEngine::Note, "%0");
  SourceManager& SM = m_Diags.getSourceManager();
  for (const auto& [Diag, HasNoLine, For] : m_Held) {
    m_Diags.Report(Diag);
    if (!HasNoLine || Diag.getLevel() == DiagnosticsEngine::Note)
      continue;
    // Right after the diagnostic and ahead of what Sema added to it, which is
    // where clang puts the context of a diagnostic.
    if (For)
      m_Diags.Report(StoredDiagnostic(
          DiagnosticsEngine::Note, NoteID,
          "in the code clad generated for this statement",
          FullSourceLoc(For->getBeginLoc(), SM),
          CharSourceRange::getTokenRange(For->getSourceRange()),
          /*Fixits=*/{}));
    if (!m_Where.empty())
      m_Diags.Report(StoredDiagnostic(DiagnosticsEngine::Note, NoteID, m_Where,
                                      FullSourceLoc(m_WhereAt, SM),
                                      /*Ranges=*/{}, /*Fixits=*/{}));
  }
}

void GeneratedCodeDiagnostics::HandleDiagnostic(DiagnosticsEngine::Level Level,
                                                const Diagnostic& Info) {
  const bool HasNoLine =
      Info.hasSourceManager() && m_Code.hasNoLine(Info.getLocation());
  if (HasNoLine) {
    llvm::SmallString<128> Message;
    Info.FormatDiagnostic(Message);
    m_Held.push_back({StoredDiagnostic(Level, Info.getID(), Message),
                      /*HasNoLine=*/true, m_Code.currentStatement()});
    return;
  }
  // Held too once one is, or it would come out ahead of that one.
  if (!m_Held.empty()) {
    m_Held.push_back({StoredDiagnostic(Level, Info)});
    return;
  }
  m_Client->HandleDiagnostic(Level, Info);
  // The compiler reads its error count from whichever consumer is installed.
  NumWarnings = m_Client->getNumWarnings();
  NumErrors = m_Client->getNumErrors();
}

} // namespace clad
