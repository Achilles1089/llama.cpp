// test-prompt-cache-held.cpp — [forge] THE HELD ENTRY NEVER DANGLES (2026-12-15).
//
// Live, 2026-12-15 01:22:00 on the Studio's lead (build-live26): SIGSEGV in common_prompt_checkpoint::size() inside
// server_prompt_cache::alloc. The slot pick marks the RAM entry the incoming request will load (hold_better → `held`),
// then saves the outgoing slot's state (prompt_save → alloc). alloc erased stale entries in two loops — an older state
// of the same key, and a state fully contained in the one being saved — without asking whether it was the held one, so
// `held` pointed at a freed list node and `held->size()` (alloc's headroom check) walked freed checkpoints.
// forget_key erased the same way.
//
// No model needed: the cache is plain data. Exit 0 = every check passed.

#include "../tools/server/server-task.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static int g_fail = 0;

#define CHECK(cond, what) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s\n", what); g_fail++; } \
                               else { std::fprintf(stderr, "ok:   %s\n", what); } } while (0)

static server_prompt mk(const std::string & key, int from, int to, int64_t t_proc, int n_ckpt = 1) {
    llama_tokens toks;
    for (int i = from; i <= to; ++i) {
        toks.push_back(i);
    }
    server_prompt p{ server_tokens(toks, false), {}, key, t_proc };
    for (int c = 0; c < n_ckpt; ++c) {
        common_prompt_checkpoint ck{};
        ck.n_tokens = to - from;
        ck.pos_min  = 0;
        ck.pos_max  = to - from;
        ck.data_tgt.assign(4096, (uint8_t) c);   // real bytes: a freed node's checkpoint walk is what crashed
        p.checkpoints.push_back(ck);
    }
    return p;
}

// is `p` one of the cache's live entries?
static bool live(const server_prompt_cache & pc, const server_prompt_cache_state * p) {
    for (const auto & s : pc.states) {
        if (&s == p) {
            return true;
        }
    }
    return false;
}

static int n_key(const server_prompt_cache & pc, const std::string & key) {
    int n = 0;
    for (const auto & s : pc.states) {
        n += s.prompt.key == key;
    }
    return n;
}

int main() {
    // H1 · THE CRASH: the held entry is an OLDER state of the same key as the state being saved (the same chat,
    // reopened: its older RAM state is what the incoming request loads, the slot's newer state is what leaves it)
    {
        server_prompt_cache pc(1024, 0);
        pc.alloc(mk("chat", 1, 100, 1000), 1 << 16, 0);
        pc.held = &pc.states.back();
        server_prompt_cache::alloc_status st = server_prompt_cache::ALLOC_OK;
        const auto * got = pc.alloc(mk("chat", 1, 150, 2000), 1 << 16, 0, &st);
        CHECK(got != nullptr && st == server_prompt_cache::ALLOC_OK, "H1 the newer state of the key is saved");
        CHECK(pc.held == nullptr || live(pc, pc.held), "H1 ★ held never points at an erased entry (the 01:22 segfault)");
        CHECK(pc.held != nullptr && live(pc, pc.held) && pc.held->prompt.t_proc == 1000,
              "H1 the held entry survives the save that precedes its load");
    }
    // H2 · the held entry is fully contained in the state being saved (another key)
    {
        server_prompt_cache pc(1024, 0);
        pc.alloc(mk("a", 1, 50, 1000), 1 << 16, 0);
        pc.held = &pc.states.back();
        pc.alloc(mk("b", 1, 80, 2000), 1 << 16, 0);
        CHECK(pc.held == nullptr || live(pc, pc.held), "H2 ★ held never points at an erased entry (contained)");
        CHECK(pc.held != nullptr && live(pc, pc.held) && pc.held->prompt.key == "a",
              "H2 the held entry survives a save that contains it");
    }
    // H3 · a forgotten chat whose state is held: the hold goes with it
    {
        server_prompt_cache pc(1024, 0);
        pc.alloc(mk("gone", 1, 40, 1000), 1 << 16, 0);
        pc.held = &pc.states.back();
        const size_t n = pc.forget_key("gone");
        CHECK(n == 1 && pc.states.empty(), "H3 forget_key removes the state");
        CHECK(pc.held == nullptr, "H3 ★ forget_key leaves no dangling hold");
        pc.alloc(mk("next", 1, 30, 2000), 1 << 16, 0);   // the headroom check reads `held` — must not walk freed memory
        CHECK(pc.states.size() == 1, "H3 the next save after it works");
    }
    // H4 · NOT HELD: the laws stand — one state per key (the older superseded), a contained state removed
    {
        server_prompt_cache pc(1024, 0);
        pc.alloc(mk("chat", 1, 100, 1000), 1 << 16, 0);
        pc.alloc(mk("chat", 1, 150, 2000), 1 << 16, 0);
        CHECK(n_key(pc, "chat") == 1 && pc.states.back().prompt.t_proc == 2000, "H4 an unheld older state of the key is superseded");
        pc.alloc(mk("x", 1, 20, 3000), 1 << 16, 0);
        pc.alloc(mk("y", 1, 300, 4000), 1 << 16, 0);
        CHECK(n_key(pc, "x") == 0, "H4 an unheld contained state is removed");
    }

    std::fprintf(stderr, "%s\n", g_fail ? "test-prompt-cache-held: FAILED" : "test-prompt-cache-held: ALL PASS");
    return g_fail ? 1 : 0;
}
