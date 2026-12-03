import { ogpPaths, ogpRoute } from '../../../lib/ogp-route';

export const getStaticPaths = () => ogpPaths('ja');
export const GET = ogpRoute('ja');
