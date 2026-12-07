"""Framework-free port of the official Kaggriculture engine.

Logic is a line-faithful port of
kaggle_environments/envs/kaggriculture/kaggriculture.py (1.32.7), with the
kaggle-environments framework (per-step deepcopy, JSON schema validation,
agent sandboxing) stripped out. State layout, mutation order, and every RNG
call are kept identical so that episodes replayed from the official env match
turn-for-turn — scripts/parity_check.py enforces this.

Turn indexing matches the official framework: for episodeSteps=720 the engine
plays 719 action turns (t = 0..718); the official env's first interpreter call
only initializes state. done fires after turn t == episodeSteps - 2.
"""

import math
import random

from .constants import (
    ANIMALS,
    CROPS,
    DEFAULT_CONFIG,
    FARMER_MOVES,
    HINGE_GAIN,
    LAND_ORDER,
    LAND_PRICES,
    MARKET_PARAMS,
    MAX_SHOP_INSTANCES,
    PRICE_FLOOR,
    PRODUCTS,
    SHOPS,
    TOWN_CENTER_PRODUCTS,
)


def _shape(func, x, T=None):
    x = max(0.0, x)
    if func == "linear": return x
    if func == "sq":     return x * x
    if func == "sqrt":   return math.sqrt(x)
    if func == "log":    return math.log(1.0 + x)
    if func == "log10":  return math.log10(1.0 + x)
    if func == "hinge":
        # linear in x/T below the knee, quadratic runaway past it; f(T) == 1
        # so `target` keeps its meaning. Degenerates to linear without T.
        if not T or T <= 0:
            return x
        u = x / T
        return u + HINGE_GAIN * max(0.0, u - 1.0) ** 2
    return x


def _resolve_market_params(overrides):
    resolved = {item: dict(p) for item, p in MARKET_PARAMS.items()}
    if not overrides:
        return resolved
    for item, patch in overrides.items():
        if item in resolved and isinstance(patch, dict):
            resolved[item].update(patch)
    return resolved


def market_price(item, inventory, params=None):
    p = (params or MARKET_PARAMS)[item]
    base = p["base"]
    I0 = p["I0"]
    T = p["T"]
    if inventory < I0:
        f = p["below_func"]
        amp = p["below_target"] * base / _shape(f, T, T)
        price = base + amp * _shape(f, I0 - inventory, T)
    else:
        f = p["above_func"]
        amp = p["above_target"] * base / _shape(f, T, T)
        price = base - amp * _shape(f, inventory - I0, T)
    return max(PRICE_FLOOR, int(round(price)))


def _quadrant_of(x, y, board_size):
    half = board_size // 2
    return ("N" if y < half else "S") + ("W" if x < half else "E")


def _shed_access_tiles(board_size):
    half = board_size // 2
    return [(half - 1, half - 1), (half, half - 1), (half - 1, half), (half, half)]


def _is_shed_adjacent(pos, board_size):
    return tuple(pos) in {(x, y) for (x, y) in _shed_access_tiles(board_size)}


def _default_spawn(board_size):
    for tile in _shed_access_tiles(board_size):
        if _quadrant_of(tile[0], tile[1], board_size) == "NW":
            return tile
    return (0, 0)


def _initial_tile(x, y, board_size):
    return None if _quadrant_of(x, y, board_size) == "NW" else "LOCKED"


def _new_farm(board_size, starting_money):
    return {
        "money": float(starting_money),
        "tiles": [
            [_initial_tile(x, y, board_size) for x in range(board_size)]
            for y in range(board_size)
        ],
        "farmer": list(_default_spawn(board_size)),
        "hands": [],
        "unlocked_quadrants": ["NW"],
        "hires_today": 0,
    }


def _new_private():
    return {
        "shed": {item: 0 for item in PRODUCTS + list(ANIMALS)},
        "seeds": {crop: 0 for crop in CROPS},
        "inventories": [{}],
    }


def _new_market(params=None):
    params = params or MARKET_PARAMS
    inv = {item: params[item]["I0"] for item in PRODUCTS}
    prices = {item: params[item]["base"] for item in PRODUCTS}
    market = {"inventory": inv, "prices": prices}
    if params is not MARKET_PARAMS:
        market["params"] = params
    return market


def _refresh_prices(market):
    params = market.get("params")
    for item in PRODUCTS:
        market["prices"][item] = market_price(item, market["inventory"][item], params)


def _new_plant(crop, day, turns_per_day):
    cd = CROPS[crop]
    return {
        "kind": "PLANT",
        "crop": crop,
        "planted_day": day,
        "watered_today": False,
        "consecutive_unwatered": 1,  # planting day counts as unwatered
        "yield_units": 0 if cd["ongoing"] else 1,
        "max_lifespan_step": (-1 if cd["ongoing"] else (day + cd["max_yield_day"] + 1) * turns_per_day),
        "fertilized_until_day": -1,
    }


def _new_animal(animal, day):
    a = ANIMALS[animal]
    return {
        "kind": a["structure"],
        "animal": animal,
        "placed_day": day,
        "yield_units": 0,
        "consecutive_unfed": 0,
        "fed_today": False,
        "cared_today": False,
        "fertilizer_available": False,
        "pending_care_bonus": 0,
    }


def _farmer_position(farm, idx):
    if idx == 0:
        return farm["farmer"]
    return farm["hands"][idx - 1] if idx - 1 < len(farm["hands"]) else None


def _set_farmer_position(farm, idx, pos):
    if idx == 0:
        farm["farmer"] = list(pos)
    else:
        farm["hands"][idx - 1] = list(pos)


def _farmer_inventory(private, idx):
    while len(private["inventories"]) <= idx:
        private["inventories"].append({})
    return private["inventories"][idx]


def _inv_add(inv, item, n=1):
    inv[item] = inv.get(item, 0) + n


def _inv_take(inv, item, n=1):
    if inv.get(item, 0) < n:
        return False
    inv[item] -= n
    if inv[item] == 0:
        del inv[item]
    return True


def _apply_unit_action(farm, private, idx, action, board_size, day, turns_per_day, shed_capacity=100):
    if not isinstance(action, list) or not action:
        return
    op = action[0]
    pos = _farmer_position(farm, idx)
    if pos is None:
        return
    fx, fy = pos[0], pos[1]
    inv = _farmer_inventory(private, idx)

    if op in FARMER_MOVES:
        dx, dy = FARMER_MOVES[op]
        nx, ny = fx + dx, fy + dy
        if not (0 <= nx < board_size and 0 <= ny < board_size):
            return
        _set_farmer_position(farm, idx, (nx, ny))
        return

    if op == "PASS":
        return

    tile = farm["tiles"][fy][fx]

    if op == "DROP":
        if not _is_shed_adjacent((fx, fy), board_size):
            return
        shed = private["shed"]
        for item, n in list(inv.items()):
            if n <= 0:
                del inv[item]
                continue
            room = max(0, shed_capacity - sum(shed.values()))
            take = min(n, room)
            if take > 0:
                shed[item] = shed.get(item, 0) + take
            del inv[item]
        return

    if op == "PICKUP":
        if not _is_shed_adjacent((fx, fy), board_size):
            return
        if len(action) < 2:
            return
        item = action[1]
        n = int(action[2]) if len(action) >= 3 else 1
        if n <= 0:
            return
        available = private["shed"].get(item, 0)
        n = min(n, available)
        if n <= 0:
            return
        private["shed"][item] -= n
        _inv_add(inv, item, n)
        return

    if op == "PLACE":
        if len(action) < 2:
            return
        item = action[1]
        if (
            item in ANIMALS
            and isinstance(tile, dict)
            and tile.get("kind") == ANIMALS[item]["structure"]
            and "animal" not in tile
        ):
            if _inv_take(inv, item, 1):
                farm["tiles"][fy][fx] = _new_animal(item, day)
            return
        if _is_shed_adjacent((fx, fy), board_size):
            n = int(action[2]) if len(action) >= 3 else 1
            if n <= 0:
                return
            n = min(n, inv.get(item, 0))
            if n <= 0:
                return
            current = sum(private["shed"].values())
            room = max(0, shed_capacity - current)
            n = min(n, room)
            if n <= 0:
                return
            inv[item] -= n
            if inv[item] == 0:
                del inv[item]
            private["shed"][item] = private["shed"].get(item, 0) + n
        return

    if tile == "LOCKED":
        return

    if op == "PLANT":
        if len(action) < 2:
            return
        crop = action[1]
        if crop not in CROPS:
            return
        if tile is not None:
            return
        if private["seeds"].get(crop, 0) <= 0:
            return
        private["seeds"][crop] -= 1
        farm["tiles"][fy][fx] = _new_plant(crop, day, turns_per_day)
        return

    if op == "WATER":
        if not (isinstance(tile, dict) and tile.get("kind") == "PLANT"):
            return
        if tile["watered_today"]:
            return
        tile["watered_today"] = True
        crop_data = CROPS[tile["crop"]]
        if not crop_data["ongoing"]:
            age_days = day - tile["planted_day"]
            window_start = (crop_data["max_yield_day"] + 1) // 2
            if window_start <= age_days <= crop_data["max_yield_day"]:
                bonus = 2 if tile["fertilized_until_day"] >= day else 1
                tile["yield_units"] = min(crop_data["max_yield"], tile["yield_units"] + bonus)
        return

    if op == "HARVEST":
        if not isinstance(tile, dict):
            return
        if tile.get("yield_units", 0) <= 0:
            return
        if tile.get("kind") == "PLANT":
            crop_data = CROPS[tile["crop"]]
            if day - tile["planted_day"] < crop_data["first_yield_day"]:
                return
            units = tile["yield_units"]
            tile["yield_units"] = 0
            _inv_add(inv, tile["crop"], units)
            if not crop_data["ongoing"]:
                farm["tiles"][fy][fx] = None
        elif "animal" in tile:
            units = tile["yield_units"]
            tile["yield_units"] = 0
            _inv_add(inv, ANIMALS[tile["animal"]]["product"], units)
        return

    if op == "FERTILIZE":
        if not (isinstance(tile, dict) and tile.get("kind") == "PLANT"):
            return
        if not _inv_take(inv, "FERTILIZER", 1):
            return
        tile["fertilized_until_day"] = max(tile.get("fertilized_until_day", -1), day + 2)
        return

    if op == "DIG":
        if tile is None:
            return
        if isinstance(tile, dict) and "animal" in tile:
            return
        farm["tiles"][fy][fx] = None
        return

    if op == "BUILD_COOP":
        if tile is not None:
            return
        farm["tiles"][fy][fx] = {"kind": "COOP"}
        return

    if op == "BUILD_PASTURE":
        if tile is not None:
            return
        farm["tiles"][fy][fx] = {"kind": "PASTURE"}
        return

    if op == "FEED":
        if not (isinstance(tile, dict) and "animal" in tile):
            return
        if tile["fed_today"]:
            return
        if not _inv_take(inv, "WHEAT", 1):
            return
        tile["fed_today"] = True
        return

    if op == "COLLECT_FERTILIZER":
        if not (isinstance(tile, dict) and "animal" in tile):
            return
        if not tile["fertilizer_available"]:
            return
        tile["fertilizer_available"] = False
        _inv_add(inv, "FERTILIZER", 1)
        return

    if op == "CARE":
        if not (isinstance(tile, dict) and "animal" in tile):
            return
        if tile["cared_today"]:
            return
        tile["cared_today"] = True
        return


def _spawn_hand(farm, board_size):
    occupants = {tile: 0 for tile in _shed_access_tiles(board_size)}
    all_pos = [tuple(farm["farmer"])] + [tuple(p) for p in farm["hands"]]
    for pos in all_pos:
        if pos in occupants:
            occupants[pos] += 1
    best = sorted(occupants.items(), key=lambda kv: (kv[1], _shed_access_tiles(board_size).index(kv[0])))
    return list(best[0][0])


def _parse_order(order):
    if not isinstance(order, list) or not order:
        return None
    op = order[0]
    if op == "HIRE":
        return {"type": "HIRE"}
    if op == "BUY_LAND":
        return {"type": "BUY_LAND"}
    if op in ("BUY_SEED", "BUY_PRODUCT", "BUY_ANIMAL", "SELL"):
        if len(order) < 3:
            return None
        try:
            n = int(order[2])
        except (TypeError, ValueError):
            return None
        if n <= 0:
            return None
        return {"type": op, "item": order[1], "remaining": n}
    return None


def _commit_unit(op, item, price, farm, private, market, shed_capacity=100):
    if op == "SELL":
        if private["shed"].get(item, 0) <= 0:
            return False
        private["shed"][item] -= 1
        farm["money"] += price
        if price > 1:
            market["inventory"][item] += 1
        return True
    if op == "BUY_PRODUCT":
        if farm["money"] < price:
            return False
        if sum(private["shed"].values()) >= shed_capacity:
            return False
        farm["money"] -= price
        private["shed"][item] = private["shed"].get(item, 0) + 1
        market["inventory"][item] -= 1
        return True
    if op == "BUY_SEED":
        if farm["money"] < price:
            return False
        farm["money"] -= price
        private["seeds"][item] = private["seeds"].get(item, 0) + 1
        return True
    if op == "BUY_ANIMAL":
        if farm["money"] < price:
            return False
        if sum(private["shed"].values()) >= shed_capacity:
            return False
        farm["money"] -= price
        private["shed"][item] = private["shed"].get(item, 0) + 1
        return True
    return False


def _fib(n):
    a, b = 1, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def _hire_cost(n_already_today, mult=1):
    return mult * _fib(n_already_today)


class Engine:
    """One Kaggriculture episode. Deterministic given (config, seed, actions).

    Observations returned by reset()/step() reference live internal state —
    they mutate on the next step(). Copy if you need snapshots.
    """

    def __init__(self, config=None, seed=None):
        self.config = dict(DEFAULT_CONFIG)
        if config:
            self.config.update(config)
        self.episode_steps = int(self.config["episodeSteps"])
        self.board_size = int(self.config["boardSize"])
        self.turns_per_day = max(1, int(self.config["turnsPerDay"]))
        self.shed_capacity = int(self.config["shedCapacity"])
        self.max_orders = max(1, int(self.config["maxMarketOrdersPerTurn"]))
        self.hire_mult = int(self.config["farmHandCostMult"])
        self.weed_chance = float(self.config["weedSpawnChance"])
        self.shop_unlock_interval = max(1, int(self.config["townShopUnlockInterval"]))
        self.shop_sell_interval = max(1, int(self.config["townShopSellInterval"]))
        self.center_sell_interval = max(1, int(self.config["townCenterSellInterval"]))
        self.reset(seed if seed is not None else self.config.get("seed"))

    # ------------------------------------------------------------------ setup

    def reset(self, seed=None):
        if seed is None:
            seed = random.getrandbits(31)
        self.seed = int(seed)
        overrides = self.config.get("marketParams")
        params = _resolve_market_params(overrides) if overrides else None
        self.farms = [_new_farm(self.board_size, int(self.config["startingMoney"])) for _ in range(2)]
        self.privates = [_new_private() for _ in range(2)]
        self.market = _new_market(params)
        self.town = {"unlocked_shops": []}
        self.t = 0        # turns applied so far; also the obs "step" field
        self.day = 0
        self.hour = 0
        self.done = False
        self.rewards = [None, None]
        # per-day exogenous-event record (weed spawns, shop draw) — consumed by
        # the torch-env parity driver; recording adds no RNG calls.
        self.event_log = []
        return self.observe_all()

    def observe(self, player):
        return {
            "player": player,
            "step": self.t,
            "day": self.day,
            "hour": self.hour,
            "farms": self.farms,
            "private": self.privates[player],
            "market": self.market,
            "town": self.town,
        }

    def observe_all(self):
        return [self.observe(0), self.observe(1)]

    # ------------------------------------------------------------------- turn

    def step(self, actions):
        """Apply one turn. actions = [action_p0, action_p1] (engine dicts)."""
        if self.done:
            return self.observe_all(), self.rewards, True

        step = self.t
        day = step // self.turns_per_day

        for i in range(2):
            action = actions[i] if isinstance(actions[i], dict) else {}
            farmer_action = action.get("farmer", ["PASS"])
            hands_actions = action.get("hands", [])
            if not isinstance(hands_actions, list):
                hands_actions = []

            # Atomic PLANT validation (official: over-demanded crops are all dropped).
            unit_actions = [farmer_action, *hands_actions]
            plant_demand = {}
            for a in unit_actions:
                if isinstance(a, list) and len(a) >= 2 and a[0] == "PLANT":
                    plant_demand[a[1]] = plant_demand.get(a[1], 0) + 1
            seeds = self.privates[i]["seeds"]
            blocked = {crop for crop, n in plant_demand.items() if n > seeds.get(crop, 0)}

            def _allowed(a):
                if isinstance(a, list) and len(a) >= 2 and a[0] == "PLANT" and a[1] in blocked:
                    return ["PASS"]
                return a

            _apply_unit_action(self.farms[i], self.privates[i], 0, _allowed(farmer_action),
                               self.board_size, day, self.turns_per_day, self.shed_capacity)
            for h_idx, hand_action in enumerate(hands_actions):
                _apply_unit_action(self.farms[i], self.privates[i], h_idx + 1,
                                   _allowed(hand_action), self.board_size, day,
                                   self.turns_per_day, self.shed_capacity)

        self._process_market(actions)
        self._town_consume(step)
        for farm in self.farms:
            self._decay_plants(farm, step)
        if (step + 1) % self.turns_per_day == 0:
            self._end_of_day(day)

        self.t = step + 1
        self.day = self.t // self.turns_per_day
        self.hour = self.t % self.turns_per_day

        if step >= self.episode_steps - 2:
            self.done = True
            self.rewards = [float(self.farms[0]["money"]), float(self.farms[1]["money"])]

        return self.observe_all(), self.rewards, self.done

    def run(self, agents, max_turns=None):
        """Play out the episode with two agent callables; returns final rewards."""
        limit = self.episode_steps - 1 if max_turns is None else max_turns
        while not self.done and self.t < limit:
            obs = self.observe_all()
            self.step([agents[0](obs[0]), agents[1](obs[1])])
        return self.rewards

    # ----------------------------------------------------------------- market

    def _process_market(self, actions):
        market = self.market
        farms = self.farms
        privates = self.privates

        queues = []
        for i in range(2):
            action = actions[i] if isinstance(actions[i], dict) else {}
            m = action.get("market", []) if isinstance(action, dict) else []
            q = list(m) if isinstance(m, list) else []
            queues.append(q[:self.max_orders])

        max_len = max((len(q) for q in queues), default=0)
        for i in range(max_len):
            order_states = []
            for player_id, q in enumerate(queues):
                ostate = None
                if i < len(q):
                    ostate = _parse_order(q[i])
                order_states.append(ostate)

            for player_id, ostate in enumerate(order_states):
                if ostate is None:
                    continue
                op = ostate["type"]
                if op == "HIRE":
                    self._do_hire(farms[player_id], privates[player_id])
                    order_states[player_id] = None
                elif op == "BUY_LAND":
                    self._do_buy_land(farms[player_id])
                    order_states[player_id] = None

            idx_esc = 0
            while True:
                idx_esc += 1
                if idx_esc >= 100_000:
                    break
                quoted = [None, None]
                for player_id, ostate in enumerate(order_states):
                    if ostate is None or ostate["remaining"] <= 0:
                        continue
                    op = ostate["type"]
                    item = ostate["item"]
                    if op == "SELL" and item in PRODUCTS:
                        quoted[player_id] = ("SELL", item, market_price(item, market["inventory"][item], market.get("params")), ostate)
                    elif op == "BUY_PRODUCT" and item in ("WHEAT", "FERTILIZER"):
                        quoted[player_id] = ("BUY_PRODUCT", item, market_price(item, market["inventory"][item] - 1, market.get("params")), ostate)
                    elif op == "BUY_SEED" and item in CROPS:
                        quoted[player_id] = ("BUY_SEED", item, CROPS[item]["seed"], ostate)
                    elif op == "BUY_ANIMAL" and item in ANIMALS:
                        quoted[player_id] = ("BUY_ANIMAL", item, ANIMALS[item]["cost"], ostate)
                    else:
                        order_states[player_id] = None

                if all(q is None for q in quoted):
                    break

                committed_any = False
                for player_id, q in enumerate(quoted):
                    if q is None:
                        continue
                    op, item, price, ostate = q
                    ok = _commit_unit(op, item, price, farms[player_id], privates[player_id], market, self.shed_capacity)
                    if ok:
                        ostate["remaining"] -= 1
                        committed_any = True
                    else:
                        order_states[player_id] = None

                if not committed_any:
                    break

            _refresh_prices(market)

    def _do_hire(self, farm, private):
        cost = _hire_cost(farm["hires_today"], self.hire_mult)
        if farm["money"] < cost:
            return
        farm["money"] -= cost
        farm["hires_today"] += 1
        farm["hands"].append(_spawn_hand(farm, self.board_size))
        private["inventories"].append({})

    def _do_buy_land(self, farm):
        n_unlocked_extra = len(farm["unlocked_quadrants"]) - 1
        if n_unlocked_extra >= len(LAND_ORDER):
            return
        cost = LAND_PRICES[n_unlocked_extra]
        if farm["money"] < cost:
            return
        farm["money"] -= cost
        quadrant = LAND_ORDER[n_unlocked_extra]
        farm["unlocked_quadrants"].append(quadrant)
        for y in range(self.board_size):
            for x in range(self.board_size):
                if _quadrant_of(x, y, self.board_size) == quadrant and farm["tiles"][y][x] == "LOCKED":
                    farm["tiles"][y][x] = None

    # ------------------------------------------------------------------- town

    def _town_consume(self, step):
        market = self.market
        if step % self.shop_sell_interval == 0:
            for shop_name in self.town.get("unlocked_shops", []):
                products = SHOPS[shop_name]
                multiplier = 2 if len(products) == 1 else 1
                for item in products:
                    market["inventory"][item] -= multiplier
        if step % self.center_sell_interval == 0:
            for item in TOWN_CENTER_PRODUCTS:
                market["inventory"][item] -= 1
        _refresh_prices(market)

    # ------------------------------------------------------------ end of turn

    def _decay_plants(self, farm, step):
        board_size = self.board_size
        for y in range(board_size):
            for x in range(board_size):
                tile = farm["tiles"][y][x]
                if not isinstance(tile, dict) or tile.get("kind") != "PLANT":
                    continue
                mls = tile["max_lifespan_step"]
                if mls < 0 or step < mls:
                    continue
                if (step - mls) % 2 != 0:
                    continue
                tile["yield_units"] -= 1
                if tile["yield_units"] <= 0:
                    farm["tiles"][y][x] = {"kind": "WEED"}

    def _daily_refresh_plants(self, farm, current_day):
        board_size = self.board_size
        next_day = current_day + 1
        for y in range(board_size):
            for x in range(board_size):
                tile = farm["tiles"][y][x]
                if not isinstance(tile, dict) or tile.get("kind") != "PLANT":
                    continue
                was_watered = tile["watered_today"]
                if was_watered:
                    tile["consecutive_unwatered"] = 0
                else:
                    tile["consecutive_unwatered"] += 1
                tile["watered_today"] = False
                if tile["consecutive_unwatered"] >= 2:
                    farm["tiles"][y][x] = {"kind": "WEED"}
                    continue
                cd = CROPS[tile["crop"]]
                if not cd["ongoing"]:
                    continue
                days_since_first = next_day - tile["planted_day"] - cd["first_yield_day"]
                if days_since_first < 0:
                    continue
                interval = cd["interval"]
                if days_since_first % interval != 0:
                    continue
                production_count = days_since_first // interval + 1
                if production_count > cd["max_yield"]:
                    continue
                fertilized = was_watered and tile.get("fertilized_until_day", -1) >= current_day
                tile["yield_units"] = min(cd["max_yield"], tile["yield_units"] + (2 if fertilized else 1))
                if production_count == cd["max_yield"]:
                    tile["max_lifespan_step"] = (next_day + 1) * self.turns_per_day

    def _daily_refresh_animals(self, farm, day):
        board_size = self.board_size
        next_day = day + 1
        for y in range(board_size):
            for x in range(board_size):
                tile = farm["tiles"][y][x]
                if not (isinstance(tile, dict) and "animal" in tile):
                    continue
                if tile["fed_today"]:
                    tile["consecutive_unfed"] = 0
                else:
                    tile["consecutive_unfed"] += 1
                if tile["consecutive_unfed"] >= 2:
                    farm["tiles"][y][x] = {"kind": ANIMALS[tile["animal"]]["structure"]}
                    continue
                a = ANIMALS[tile["animal"]]
                days_since_first = next_day - tile["placed_day"] - a["first_yield_day"]
                if days_since_first >= 0 and days_since_first % a["interval"] == 0:
                    base = 1
                    bonus = tile.pop("pending_care_bonus", 0) if tile["fed_today"] else 0
                    tile["yield_units"] = min(a["max_held"], tile["yield_units"] + base + bonus)
                    tile["pending_care_bonus"] = 0
                if tile["cared_today"] and tile["fed_today"]:
                    tile["pending_care_bonus"] = tile.get("pending_care_bonus", 0) + 1
                tile["fertilizer_available"] = True
                tile["fed_today"] = False
                tile["cared_today"] = False

    def _spawn_weeds(self, farm, rng, record=None):
        board_size = self.board_size
        for y in range(board_size):
            for x in range(board_size):
                if farm["tiles"][y][x] is None and rng.random() < self.weed_chance:
                    farm["tiles"][y][x] = {"kind": "WEED"}
                    if record is not None:
                        record.append((x, y))

    def _drop_inventories_to_shed(self, private):
        shed = private["shed"]
        for inv in private["inventories"]:
            for item, n in list(inv.items()):
                if n <= 0:
                    del inv[item]
                    continue
                current = sum(v for k, v in shed.items())
                room = max(0, self.shed_capacity - current)
                take = min(n, room)
                if take > 0:
                    shed[item] = shed.get(item, 0) + take
                del inv[item]

    def _end_of_day(self, day):
        # Same RNG stream as the official engine: one Random seeded per day,
        # consumed by player 0's weed rolls, then player 1's, then the shop draw.
        rng = random.Random((self.seed * 1_000_003) ^ day)

        events = {"day": day, "weeds": [[], []], "shop": None}
        for player_id, farm in enumerate(self.farms):
            private = self.privates[player_id]
            self._daily_refresh_plants(farm, day)
            self._daily_refresh_animals(farm, day)
            self._spawn_weeds(farm, rng, record=events["weeds"][player_id])
            self._drop_inventories_to_shed(private)
            farm["farmer"] = list(_default_spawn(self.board_size))
            farm["hands"] = []
            farm["hires_today"] = 0
            private["inventories"] = [{}]

        next_day = day + 1
        if next_day > 0 and next_day % self.shop_unlock_interval == 0:
            if len(self.town["unlocked_shops"]) < MAX_SHOP_INSTANCES:
                shop = rng.choice(sorted(SHOPS))
                self.town["unlocked_shops"].append(shop)
                events["shop"] = shop
        self.event_log.append(events)
