(define (problem logistics-01)
  (:domain logistics)
  (:objects
    truck-1 - vehicle
    depot-rear depot-mid depot-front - depot
    ammo-pallet fuel-bladder - supply
  )
  (:init
    (at truck-1 depot-rear)
    (road depot-rear depot-mid) (road depot-mid depot-rear)
    (road depot-mid depot-front) (road depot-front depot-mid)
    (supply-at ammo-pallet depot-rear)
    (supply-at fuel-bladder depot-rear)
  )
  (:goal (and (supply-at ammo-pallet depot-front) (supply-at fuel-bladder depot-front)))
)