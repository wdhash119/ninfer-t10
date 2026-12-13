#include "models/qwen4_exp/shared_kv.h"
#include "core/device.h"
#include "ninfer/request.h"

#include <iostream>
#include <stdexcept>

namespace {

using ninfer::models::qwen4_exp::SharedKVPool;
using ninfer::models::qwen4_exp::SharedKVPrefix;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

SharedKVPrefix prefix(std::size_t tokens, std::uint64_t media = 0) {
    SharedKVPrefix out;
    out.tokens.resize(tokens, 7);
    if (media != 0) { out.media.push_back({.begin = 0, .count = 1, .key = media}); }
    return out;
}

void published_pages_outlive_their_source() {
    SharedKVPool pool(4);
    auto source = pool.make_table(2);
    pool.prepare_write(*source, 0, 128, {});
    const auto key = prefix(128);
    pool.publish(*source, key);
    require(pool.stats().used == 2 && pool.stats().shared == 2 && pool.stats().prefixes == 1,
            "publication retains one registry reference per complete frame");

    auto other = pool.make_table(2);
    require(pool.attach(*other, key, 128) && other->shared[0] && other->shared[1],
            "an exact prefix attaches both immutable pages");
    pool.reset_table(*source);
    require(pool.stats().used == 2,
            "resetting the source does not free the published identity or its attached session");
    pool.unpublish(key);
    require(pool.stats().used == 2 && pool.stats().prefixes == 0,
            "unpublishing drops only the registry's references");
    pool.reset_table(*other);
    require(pool.stats().used == 0, "the last table release returns every frame");
}

void divergent_writes_copy_on_write() {
    SharedKVPool pool(4);
    auto source = pool.make_table(2);
    pool.prepare_write(*source, 0, 128, {});
    const auto key = prefix(128);
    pool.publish(*source, key);
    auto other = pool.make_table(2);
    require(pool.attach(*other, key, 128), "the second session shares the prefix");
    const auto original = other->frames[1];
    std::uint32_t copied = 0;
    pool.prepare_write(*other, 64, 1, [&](std::uint32_t destination, std::uint32_t from) {
        require(from == original && destination != original, "COW copies the old physical frame");
        ++copied;
    });
    require(copied == 1 && other->frames[1] != original && !other->shared[1] &&
                source->frames[1] == original && source->shared[1],
            "a divergent write changes only the writer's table and leaves the source immutable");
    require(pool.stats().used == 3, "COW takes one additional frame");
    pool.reset_table(*source);
    pool.reset_table(*other);
    pool.unpublish(key);
    require(pool.stats().used == 0, "COW frames also return after the last release");
}

void tails_and_media_stay_private_and_exact() {
    SharedKVPool pool(5);
    auto source = pool.make_table(2);
    pool.prepare_write(*source, 0, 65, {});
    const auto key = prefix(65, 99);
    pool.publish(*source, key);
    auto other = pool.make_table(2);
    require(pool.attach(*other, key, 65) && other->shared[0] && !other->shared[1],
            "a restored partial tail is private even when its complete prefix is shared");
    require(pool.stats().used == 3, "the two private tails each take a frame beside the shared page");

    auto wrong_media = pool.make_table(2);
    require(!pool.attach(*wrong_media, prefix(65, 100), 65) && !wrong_media->shared[0],
            "different media identity cannot attach the published prefix");
    pool.reset_table(*source);
    pool.reset_table(*other);
    pool.reset_table(*wrong_media);
    pool.unpublish(key);
    require(pool.stats().used == 0, "all tail and non-matching frames are reclaimable");
}

void incomplete_prefixes_do_not_publish() {
    SharedKVPool pool(3);
    auto table = pool.make_table(2);
    pool.prepare_write(*table, 0, 64, {});
    pool.publish(*table, prefix(128));
    require(pool.stats().prefixes == 0,
            "a prefix with an unmaterialized later page is not published");
    auto other = pool.make_table(2);
    require(!pool.attach(*other, prefix(128), 128),
            "an unpublished prefix takes the private host-image fallback");
    pool.reset_table(*table);
    pool.reset_table(*other);
}

void capacity_is_a_hard_shared_limit() {
    SharedKVPool pool(1);
    auto first = pool.make_table(1);
    auto second = pool.make_table(1);
    pool.prepare_write(*first, 0, 1, {});
    require(!pool.can_prepare_write(*second, 0, 1),
            "admission preflight rejects a second session before any CUDA work");
    bool refused = false;
    try {
        pool.prepare_write(*second, 0, 1, {});
    } catch (const ninfer::RequestError& error) {
        refused = std::string(error.what()).find("shared KV capacity") != std::string::npos;
    }
    require(refused, "two sessions cannot allocate past the one shared capacity");
    pool.reset_table(*first);
    require(pool.can_prepare_write(*second, 0, 1),
            "admission preflight accepts a released frame");
    pool.prepare_write(*second, 0, 1, {});
    require(pool.stats().used == 1, "a released frame is immediately reusable by another session");
    pool.reset_table(*second);
}

} // namespace

int main() {
    try {
        ninfer::DeviceContext device(0);
        published_pages_outlive_their_source();
        divergent_writes_copy_on_write();
        tails_and_media_stay_private_and_exact();
        incomplete_prefixes_do_not_publish();
        capacity_is_a_hard_shared_limit();
        std::cout << "shared KV pool checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
