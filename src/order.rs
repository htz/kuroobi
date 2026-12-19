//! What the solver orders moves and seeds its windows with.

#[cfg(feature = "nnue-order")]
pub use nnue_order::OrderEval;

#[cfg(not(feature = "nnue-order"))]
pub use end_order::OrderEval;

#[cfg(not(feature = "nnue-order"))]
mod end_order {
    use crate::board::Board;
    use crate::color::Color;
    use crate::endnet::{EndNet, DISC, MAX_EMPTIES};
    use crate::nnue::Nnue;
    use crate::pattern_index::{PatternIndexer, PatternIndices};
    use std::sync::Arc;

    /// The endgame network, with the NNUE above the empties it reads.
    #[derive(Clone)]
    pub struct OrderEval {
        net: Arc<EndNet>,
        nnue: Option<Arc<Nnue>>,
    }

    impl OrderEval {
        pub fn new(net: Arc<EndNet>, nnue: Arc<Nnue>) -> OrderEval {
            OrderEval {
                net,
                nnue: Some(nnue),
            }
        }

        /// The endgame network alone, all zeros: positions it does not read are worth nothing.
        #[cfg(test)]
        pub fn zeroed() -> OrderEval {
            OrderEval {
                net: Arc::new(EndNet::zeroed()),
                nnue: None,
            }
        }

        pub fn indexer(&self) -> &PatternIndexer {
            self.net.indexer()
        }

        /// The value for the side to move.
        #[inline(always)]
        pub fn eval_order_bb(
            &self,
            player: u64,
            opponent: u64,
            color: Color,
            indices: &PatternIndices,
        ) -> f32 {
            let empties = 64 - (player | opponent).count_ones() as u8;
            if (1..=MAX_EMPTIES).contains(&empties) {
                return self.net.eval_raw(indices, color, empties) as f32 * (1.0 / DISC);
            }
            let b = Board::from_sides(player, opponent, color);
            self.nnue.as_ref().map_or(0.0, |nn| {
                nn.eval_from_indices(&nn.indices(b.black, b.white), &b)
            })
        }
    }
}

#[cfg(feature = "nnue-order")]
mod nnue_order {
    use crate::board::Board;
    use crate::color::Color;
    use crate::nnue::Nnue;
    use crate::pattern_index::{PatternIndexer, PatternIndices};
    use std::sync::Arc;

    /// The order network orders positions with this many empties or fewer; 18 and 22 were slower on FFO 40-59.
    #[cfg(feature = "order-nnue")]
    pub const ORDER_NNUE_MAX_EMPTIES: u8 = 20;

    /// The NNUE standing in for the endgame network, for builds that ship one model.
    #[derive(Clone)]
    pub struct OrderEval {
        nn: Arc<Nnue>,
        #[cfg(feature = "order-nnue")]
        order: Option<Arc<crate::nnue::OrderNnue>>,
    }

    impl OrderEval {
        pub fn new(nn: Arc<Nnue>) -> OrderEval {
            OrderEval {
                nn,
                #[cfg(feature = "order-nnue")]
                order: None,
            }
        }

        /// Orders up to [`ORDER_NNUE_MAX_EMPTIES`] with `order`, which must read the search's indices (`KUROOBI_PATTERNS`).
        #[cfg(feature = "order-nnue")]
        pub fn with_order_nnue(nn: Arc<Nnue>, order: Arc<crate::nnue::OrderNnue>) -> OrderEval {
            OrderEval {
                nn,
                order: Some(order),
            }
        }

        pub fn indexer(&self) -> &PatternIndexer {
            self.nn.indexer()
        }

        pub fn eval_indices(&self, board: &Board, indices: &PatternIndices) -> f32 {
            #[cfg(feature = "order-nnue")]
            if let Some(order) = self
                .order
                .as_deref()
                .filter(|_| board.empty_count() <= ORDER_NNUE_MAX_EMPTIES)
            {
                return order.eval_from_indices(indices, board);
            }
            self.nn.eval_from_indices(indices, board)
        }

        pub fn eval_order_bb(
            &self,
            player: u64,
            opponent: u64,
            color: Color,
            indices: &PatternIndices,
        ) -> f32 {
            let b = Board::from_sides(player, opponent, color);
            self.eval_indices(&b, indices)
        }
    }
}
