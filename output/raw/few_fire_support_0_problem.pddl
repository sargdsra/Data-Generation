(define (problem fire-support-01)
  (:domain fire_support)
  (:objects
    battery-1 observer-1 - unit
    enemy-nest-1 - target
    pos-alpha pos-bravo depot-charlie - location
  )
  (:init
    (at battery-1 pos-alpha)
    (at observer-1 pos-alpha)
    (located enemy-nest-1 pos-bravo)
    (in-range battery-1 enemy-nest-1)
    (has-ammo battery-1)
    (supply-point depot-charlie)
  )
  (:goal (and (neutralized enemy-nest-1) (has-ammo battery-1)))
)